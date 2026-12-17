"""Project one unit query to a prescribed set of 15 results.

All scores are exact dense scans in the input precision. Use one BLAS thread
per worker. The projection controls set membership; order inside the set may
change. The direction is verified against all eligible documents before return.
"""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import nnls


def project(X, z, ids, skip=-1):
    """Return (unit query, success, angle in degrees). X contains unit rows.

    On failure the query reverts to z; the reported angle is that of the
    attempted direction. The score margin 1e-4 applies before normalization.
    """
    ids = np.asarray(ids, dtype=np.int64)
    if (ids.shape != (15,) or len(set(ids)) != 15 or skip in ids or
            np.min(ids) < 0 or np.max(ids) >= len(X)):
        raise ValueError("Expected 15 distinct eligible document indices")
    q = np.asarray(z, dtype=np.float64)
    q = q / np.linalg.norm(q)
    v = q
    cuts = []
    seen = set()
    angle = 0.
    for _ in range(48):
        n = np.linalg.norm(v)
        if n < 1e-10:
            break
        probe = (v / n).astype(X.dtype)
        score = X @ probe
        if skip >= 0:
            score[skip] = -np.inf
        inner = score[ids]
        score[ids] = -np.inf
        i = int(np.argmin(inner))
        j = int(np.argmax(score))
        gap = float(inner[i]) - float(score[j])
        angle = float(np.rad2deg(np.arccos(np.clip((q @ v) / n, -1., 1.))))
        if gap > 0 and gap*n >= 1e-4:
            if angle <= 15.:
                return probe, True, angle
            break

        # Separate by the weakest requested item and the best excluded one.
        # Also add a few other violated constraints per full scan.
        bad = np.flatnonzero(score > inner[i] - 1.e-4/n)
        if not len(bad):
            bad = np.array([j])
        others = bad[np.argsort(-score[bad])[:5]]
        weak = np.flatnonzero(inner < score[j] + 1.e-4/n)
        new = [(ids[i], k) for k in others] + [(ids[k], j) for k in weak]
        before = len(cuts)
        for pair in new:
            if pair not in seen:
                cuts.append(pair)
                seen.add(pair)
        if len(cuts) == before or len(cuts)>160:
            break
        a,b = np.asarray(cuts).T
        A = X[a].astype(np.float64) - X[b]
        # min ||v - q||²/2 subject to A v >= margin. Its dual is
        # min_{u>=0} ||A.T u||²/2 - u.T (margin - A q).
        # Numerical safeguards: a 1e-6 margin buffer for float32, and a
        # tiny diagonal ridge for linearly dependent pair constraints.
        rhs = 1.01e-4 - A @ q
        gram = A @ A.T
        gram.flat[::len(A)+1] += 1e-11
        try:
            L = np.linalg.cholesky(gram)
            target = solve_triangular(L, rhs, lower=True, check_finite=False)
            u = nnls(L.T, target, maxiter=20*len(A))[0]
        except (RuntimeError, np.linalg.LinAlgError):
            break
        v = q + u @ A
    return q.astype(X.dtype), False, angle
