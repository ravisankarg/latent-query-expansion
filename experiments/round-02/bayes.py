"""A marginal likelihood for a second, unknown facet of the query.

All documents and queries have unit norm. A hypothetical generator draws
a primary document x uniformly. With probability 1/2 its vMF mean direction
is x. Otherwise draw a second, distinct document y uniformly and use the
direction (2*x+y)/||2*x+y||. The primary gets twice the weight so the
second facet cannot dominate. The vMF concentration k is shared by both
components. Their common log normalization cancels for ranking. For M other
eligible rows, the score in cosine units is

 L(x) = log[0.5 exp(k q'x) + 0.5/M sum_y exp(k q'(2x+y)/sqrt(5+4 x'y))]/k.

An outsider that explains a distinct part of a multi-facet request can get
support even when it is unlike the initial top results. Averaging over all
companions prevents a single lucky fit from automatically winning. The
final score averages L with the DIFF cosine in a fixed 3:1 ratio to temper
changes. This is a ranking heuristic, not a calibrated posterior. The
DIFF direction depends on q and supplies no independent observation.

We set k = sqrt(2*p*log(n)) for dimension p and n eligible rows, a heuristic
scale obtained by equating the small-concentration mean k/p with the
extreme cosine sqrt(2*log(n)/p) under an isotropic Gaussian approximation.
A truly single-topic request, correlated documents, repeated content, or
a wrong assumed mixture can lead to spurious support. No guarantees of
semantic improvement follow from the generator.

The precomputed symmetric matrix costs 4*N*N bytes for float32. Its entries
depend only on the respective pair and can instead be computed on demand.
The search below explicitly excludes self and any BEIR-omitted row.
"""
import numpy as np


def prepare(X):
    """Cache 1 / ||2*x_i + x_j|| for fast, exact enumeration of companions."""
    denom = X @ X.T
    denom *= 4.
    denom += 5.
    np.sqrt(denom, out=denom)
    np.reciprocal(denom, out=denom)
    return denom


def score(X, q, z, ids, skip, state):
    ids = np.asarray(ids, dtype=np.intp)
    n = len(X) - int(skip >= 0)
    if skip >= 0 and np.any(ids == skip):
        raise ValueError("omitted row must not be a candidate")
    qc = X @ q
    direct = qc[ids]
    if n <= 1:
        return direct
    k = float(np.sqrt(2 * X.shape[1] * np.log(n)))
    # Compute logmeanexp over distinct companions, stabilized row-wise.
    work = state[ids]
    work *= 2 * direct[:, None] + qc[None, :]
    work[np.arange(len(ids)), ids] = -np.inf
    if skip >= 0:
        work[:, skip] = -np.inf
    peak = work.max(axis=1)
    work -= peak[:, None]
    work *= k
    np.exp(work, out=work)
    paired = k * peak + np.log(work.sum(axis=1, dtype=np.float64) / (n - 1))
    marginal = (np.logaddexp(k * direct, paired) - np.log(2.)) / k
    return 0.75 * marginal + 0.25 * (X[ids] @ z)
