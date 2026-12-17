"""Local matched filter with two estimates and one verified exchange.

Inputs are normalized embeddings. All choices are fixed before evaluation.
Use a single OpenBLAS/MKL thread for these small matrices. No labels,
query cache, encoder or external state are used.

For B with 80 distractor rows, the unconstrained matched filter
  v = (I + B.T @ B)^(-1) z
maximizes (z.T @ v)^2 / (v.T @ (I + B.T @ B) @ v) up to scale.
Its numerator rewards alignment with the DIFF query. The denominator
penalizes aggregate squared responses to common nearby documents.
The inverse is computed through an 80 by 80 solve using Woodbury.

Nearby documents can include genuine positives. Suppressing their common
directions can hurt. Rank parity supplies two checks, not independent
evidence. The only hard guarantees are for the exact ranking under the
given gallery, floating-point arithmetic and deterministic tie policy.
"""
import numpy as np


def prepare(X):
    """No query-independent index is required."""
    return None


def _direction(B, z):
    B = np.asarray(B, dtype=np.float64)
    gram = B @ B.T
    gram.flat[::len(B) + 1] += 1.0
    v = z - B.T @ np.linalg.solve(gram, B @ z)
    # Positive rescaling fixes query-axis component at 1. Cap the
    # orthogonal component so all interpolates rotate by at most 3 degrees.
    h = v / float(v @ z) - z
    h *= min(1., np.tan(np.deg2rad(3.)) / max(1e-12, np.linalg.norm(h)))
    return h


def rank(X, q, z, idx, state):
    """Return (ranked IDs, unit query). q enters via its DIFF update z.

    X must already exclude any self-ID. idx maps to those same rows.
    On acceptance the first ten DIFF documents remain in the set, though
    their internal order can change. At most one replacement is allowed.
    """
    base = np.asarray(idx, dtype=np.int64)
    if base.shape != (15,) or len(X) < 200:
        if base.shape != (15,):
            raise ValueError("Expected 15 baseline indices")
        return base.copy(), z
    scores = X @ z
    order = np.argsort(-scores, kind='stable')
    if not np.array_equal(base, order[:15]):
        return base.copy(), z
    zu = np.asarray(z, dtype=np.float64)
    norm = np.linalg.norm(zu)
    zu = zu / norm
    # Ranks 41-200, alternating between even and odd ranks.
    neighborhood = X[order[40:200]]
    h0 = _direction(neighborhood[::2], zu)
    h1 = _direction(neighborhood[1::2], zu)
    if h0 @ h1 <= 0.0:
        return base.copy(), z
    h = np.column_stack((h0, h1)).astype(X.dtype)
    delta = X @ h
    trial = scores[:, None] / norm + delta
    tail = base[10:]
    trial[base] = -np.inf
    w0, w1 = np.argmax(trial, axis=0)
    if w0 != w1:
        return base.copy(), z
    candidate = int(w0)
    # Largest required step across both estimates for a given pair.
    # Reject if no incumbent can be overtaken under both corrections.
    gap = (scores[tail] - scores[candidate]) / norm
    slope = delta[candidate] - delta[tail]
    ratios = np.full_like(slope, np.inf)
    np.divide(gap[:, None] + 1e-5, slope, out=ratios, where=slope > 0.)
    steps = ratios.max(axis=1)
    step = float(steps.min())
    if step > 1.:
        return base.copy(), z
    updated = zu + (0.5 * step) * (h0 + h1)
    updated = (updated / np.linalg.norm(updated)).astype(X.dtype)
    final = np.argsort(-(X @ updated), kind='stable')[:15]
    if set(final) - set(base) != {candidate} or not set(base[:10]) <= set(final):
        return base.copy(), z
    return final, updated
