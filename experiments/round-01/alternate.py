"""One-swap contrastive Fisher expansion for unit corpus rows and unit queries.

All constants are pre-specified. No additional queries or relevance judgments
are inputs. A change is verified by a fresh exact vector scan. Stability of the
two seed subsets does not establish semantic relevance.
"""
import numpy as np


def prepare(X):
    """No index is needed. Self-document rows may be removed before rank."""
    return None


def _first(scores, k):
    cap = np.partition(scores, len(scores) - k)[len(scores) - k]
    ids = np.r_[np.flatnonzero(scores > cap),
                np.flatnonzero(scores == cap)[:k - np.sum(scores > cap)]]
    return ids[np.lexsort((ids, -scores[ids]))]


def rank(X, q, z, idx, state=None):
    """Return a top-15 ordering and its single normalized retrieval vector.

    In the tangent plane of z, maximize the standardized contrast between
    the top documents and a shell at ranks 61..156. For each half h the
    maximizing direction is proportional to
        (I + p * B.T @ B / trace(B.T @ B))^-1 * (mean_h - mean_shell)
    where B contains the centered residuals of the shell and p is the
    tangent dimensionality. Invert a shell-sized matrix via Woodbury.
    The two halves must independently prefer the proposed replacement.
    """
    z = np.asarray(z, dtype=X.dtype)
    original = (np.asarray(idx).copy(), z.copy())
    s = X @ z
    order = _first(s, 156)
    if not np.array_equal(order[:15], idx):
        return original
    # Exclude near duplicates before splitting seeds by alternating rank.
    seeds = []
    for i in order[:10]:
        if seeds and np.max(X[seeds] @ X[i]) >= .97:
            continue
        seeds.append(i)
    if len(seeds) < 6:
        return original

    shell = X[order[60:156]].astype(np.float64)
    a = X[seeds].astype(np.float64)
    ref = z.astype(np.float64)
    ref /= np.linalg.norm(ref)
    shell -= (shell @ ref)[:, None] * ref
    a -= (a @ ref)[:, None] * ref
    center = shell.mean(0)
    B = shell - center
    contrast = np.stack([a[j::2].mean(0) - center for j in range(2)], axis=1)
    ridge = np.sum(B * B) / (len(z) - 1)
    if ridge < 1e-10:
        return original
    K = B @ B.T
    K.flat[::len(B) + 1] += ridge
    V = contrast - B.T @ np.linalg.solve(K, B @ contrast)
    V -= np.outer(ref, ref @ V)
    norms = np.linalg.norm(V, axis=0)
    if min(norms) < 1e-8:
        return original
    V /= norms
    if V[:, 0] @ V[:, 1] <= .10:
        return original

    # Direction is the average of unit Fisher vectors. Do not amplify
    # disagreement by renormalizing the average. The angular cap is 9 degrees.
    direction = V.mean(1)
    slope = X @ direction.astype(X.dtype)
    cap = np.tan(np.deg2rad(9.))
    # The first change on the ray z+t*direction occurs when the highest
    # outsider beats the lowest incumbent. Check all incumbents, so an early
    # displacement of a protected document triggers abstention.
    outer = np.ones(len(X), dtype=bool)
    outer[idx] = False
    contenders = np.flatnonzero(outer & (s + cap*slope > (s[idx]+cap*slope[idx]).min()))
    if len(contenders) == 0:
        return original
    rates = slope[contenders, None] - slope[idx][None, :]
    gaps = s[idx][None, :] - s[contenders, None]
    times = np.full_like(rates, np.inf)
    np.divide(gaps, rates, out=times, where=rates > 1e-8)
    i, j = np.unravel_index(np.argmin(times), times.shape)
    a_id, b_id = contenders[i], idx[j]
    if j < 10 or not (0 < times[i,j] < cap):
        return original
    # At the cap, both halves must favor the challenger by at least .005.
    delta = X[a_id] - X[b_id]
    if min(cap * (delta @ V) - gaps[i,j]) < .005:
        return original
    # Step just beyond that crossing. Abstain on ties or additional swaps.
    t = min(cap, float(times[i,j]) + 2e-5/float(rates[i,j]))
    v = ref + t*direction
    v = (v / np.linalg.norm(v)).astype(X.dtype)
    final = _first(X @ v, 15)
    if set(final) != (set(idx) - {b_id}) | {a_id}:
        return original
    return final, v
