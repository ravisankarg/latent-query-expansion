"""Short walks over a query-conditioned document graph.

The eligible local set includes every candidate and the top 256 original
cosine documents. Edges measure angular affinity after projecting the
original query out of both documents. The residuals test for agreement
beyond the fact that both documents matched q.

Let P be the row-normalized graph and H = offdiag(P + 0.5 P^2).
For original-query seed mass p and uniform u, (p H)_i/(u H)_i is the
factor by which observation of endpoint i increases the likelihood of
query-biased versus uniform start points. This normalizes for popularity
of destinations under the identical walk. Dropping the diagonal prevents
a candidate's own seed mass from supporting it through a return walk.
The graph, seed mass and neighbors are dependent, so the ratio is a
heuristic for relevance. A bounded log factor corrects DIFF in cosine
units. No judgments, stored queries, or other model are used.
"""
import numpy as np


def prepare(X):
    """The graph is built per query. There is no persistent index."""
    return None


def score(X, q, z, ids, skip, state):
    """Return DIFF cosine plus at most 0.04 in either direction."""
    ids = np.asarray(ids, dtype=np.int64)
    if skip >= 0 and np.any(ids == skip):
        raise ValueError("excluded row in candidate pool")
    raw = X @ q
    if skip >= 0:
        raw[skip] = -np.inf
    top = np.argsort(-raw, kind="stable")[:min(256, len(X) - int(skip >= 0))]
    nodes = np.union1d(ids, top)  # sorted row IDs for deterministic ties
    loc = np.searchsorted(nodes, ids)
    Y = X[nodes]
    a = raw[nodes].astype(np.float64)
    base = (X[ids] @ z).astype(np.float64)
    if len(nodes) < 3:
        return base

    # Unit residual similarity. Near-copies cannot reinforce one another.
    C = Y @ Y.T
    r = np.sqrt(np.maximum(1.0 - a*a, 1e-12))
    affinity = np.clip((C - np.outer(a, a)) / np.outer(r, r), -1.0, 1.0)
    valid = (C < .97) & (r[:, None] > 1e-4) & (r[None, :] > 1e-4)
    affinity[~valid] = -np.inf
    np.fill_diagonal(affinity, -np.inf)
    k = min(12, len(nodes)-1)
    # Include all ties at the cutoff, so arbitrary truncation does not
    # create different edge strengths for indistinguishable documents.
    edge = np.partition(affinity, len(nodes)-k, axis=1)[:, -k]
    keep = (affinity >= edge[:, None]) & (affinity > 0)
    # 1/sqrt(d-1) is the cosine standard deviation for independent
    # isotropic residuals. It sets a scale, not a significance threshold.
    W = np.exp(np.where(keep, affinity*np.sqrt(X.shape[1]-1), -np.inf))
    P = W / np.maximum(1., W.sum(axis=1, keepdims=True))
    H = P + .5*(P @ P)
    np.fill_diagonal(H, 0.)

    # Cap extreme seed weights to avoid one outlier controlling the walk.
    temperature = .04
    mass = np.exp(np.clip((a - np.median(a))/temperature, -3., 3.))
    mass /= mass.mean()  # relative to uniform
    null = H.sum(axis=0)
    ratio = np.divide(mass @ H, null, out=np.ones_like(null), where=null > 0)
    return base + temperature*np.tanh(np.log(ratio[loc]))
