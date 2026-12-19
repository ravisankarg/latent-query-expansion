"""All functions in this file operate on vectors and row indices only."""
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import nnls

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'round-01'))
from baseline import diff, unit


def top(score, k=15):
    """Stable descending top k with row order used only to break ties."""
    t = np.partition(score, -k)[-k]
    a = np.flatnonzero(score > t)
    b = np.flatnonzero(score == t)[:k - len(a)]
    return np.concatenate([a[np.argsort(-score[a], kind='stable')], b])


def scan(X, v, omit):
    s = X @ v
    if omit >= 0:
        s[omit] = -np.inf
    return s


def angle(z, v):
    z, v = z.astype(float), v.astype(float)
    return np.degrees(np.arccos(np.clip((z @ v)/(np.linalg.norm(z)*np.linalg.norm(v)), -1, 1)))


def project(X, z, scores, ids, omit=-1):
    """Find a separating vector using a free threshold regularized around rank 15.

    Each solve is a restriction of a convex QP. Add omitted blocking rows
    until there is an exact witness. A failed solve is never used for ranking.
    """
    if len(ids) != 15 or len(set(ids)) != 15 or min(ids) < 0 or max(ids) >= len(X) or omit in ids:
        raise ValueError('Invalid target')
    floor = float(np.partition(scores, -15)[-15])
    # A unit step in the last coordinate moves the threshold by 0.25.
    start = np.r_[z.astype(float), floor / .25]
    others = scores.copy()
    others[ids] = -np.inf
    cuts = top(others, min(16, len(X) - 15 - int(omit >= 0)))
    for _ in range(15):
        idx = np.r_[ids, cuts]
        A = np.empty((len(idx), X.shape[1] + 1), dtype=float)
        A[:, :-1], A[:, -1] = X[idx], -.25
        A[15:] *= -1
        G = A @ A.T
        G.flat[::len(idx)+1] += 1e-10
        try:
            L = np.linalg.cholesky(G)
            y = solve_triangular(L, 2e-4 - A @ start, lower=True, check_finite=False)
            weights = nnls(L.T, y, maxiter=10*len(y))[0]
        except (RuntimeError, np.linalg.LinAlgError):
            return None
        v = (start + weights @ A)[:-1]
        if np.linalg.norm(v) < 1e-10:
            return None
        v = unit(v).astype('float32')
        check = scan(X, v, omit)
        boundary = check[ids].min()
        outsiders = check.copy()
        outsiders[ids] = -np.inf
        if boundary > outsiders.max() + 1.e-6:
            return v, top(check)
        outsiders[cuts] = -np.inf
        add = np.flatnonzero(outsiders >= boundary - 1.e-5)
        if not len(add) or len(cuts) >= 192:
            break
        cuts = np.r_[cuts, add[np.argsort(-outsiders[add], kind='stable')[:24]]]
    return None


class Dense:
    """Controls. The spectral control discounts axes with high corpus variance."""
    def __init__(self, X):
        self.X = X
        self.mean = X.mean(0, dtype=float)
        C = X - self.mean
        cov = C.T @ C
        scale = np.trace(cov) / len(cov)
        # Ridge filter relative to mean eigenvalue. No query statistics.
        self.filter = np.linalg.inv(np.eye(len(cov)) + cov / (4 * scale))

    def query(self, raw, omit):
        X = self.X
        q = unit(raw.astype('float32'))
        initial = scan(X, q, omit)
        first = top(initial)
        F = X[first[:5]]
        z = diff(q, F)
        s = scan(X, z, omit)
        b = top(s)
        roc = unit(q + .5 * F.mean(0))
        # Combine the direction common to the feedback items with the
        # component of the original that is unusual under the corpus prior.
        rare = unit(self.filter @ (q - self.mean))
        control = unit(.75 * z + .25 * rare).astype('float32')
        pairs = {'MiniLM': (q, first), 'DIFF': (z, b),
                 'Rocchio': (roc, top(scan(X, roc, omit))),
                 'Residual': (control, top(scan(X, control, omit)))}
        return pairs, initial, s
