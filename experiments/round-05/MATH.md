# Two tests for changing a result set

## Does a new match explain enough?

Take an illustrative gallery of 10,000 documents and a query with four
informative stems. Suppose they occur in 10, 20, 50 and 100 documents. The
smoothed information weights are about 6.86, 6.19, 5.29 and 4.60 nats. Their
sum, 22.94, exceeds the request threshold of 2 log(10,000) ≈ 18.42.

A candidate matching the two least rare clues contributes about 9.89 nats.
It clears both the absolute evidence requirement, 0.75 log(10,000) ≈ 6.91,
and the relative one, 22.94/4 ≈ 5.74. A document repeating only the rarest
clue fails the two-clue test regardless of its frequency.

Passing these tests only earns consideration. Suppose an eligible outsider
has a fused score of 0.64. If the weakest unprotected incumbent scores 0.61,
the incumbent keeps its slot with the extra 0.05. If that incumbent scores
0.57, then 0.64 beats 0.62. Other challengers can still win the slot.
The numbers here illustrate the computation, without using benchmark labels.

Information adds exactly for independent events. Nearby words often violate
that premise. Smoothing, the thresholds, the BM25 mixture, the median-based
dense rescaling and the 0.05 head start are fixed heuristics. No probability
of correctness or bound on real-world losses follows from those numbers.

## Can a single dense query retrieve the chosen set?

Let T be the proposed set, z the unit DIFF vector and X the frozen gallery.
For each eligible row i use σᵢ = +1 inside T and −1 outside. Introduce a
threshold t and a margin m = 0.0002. Put β = 0.25. Define

    w  = (v, t / β)
    w₀ = (z, t₀ / β)
    Aᵢ = σᵢ (xᵢ, −β)

where t₀ is the original fifteenth score. The quadratic program is

    minimize  ½ ‖w − w₀‖²      subject to    Aw ≥ m 1.

This asks for a small change in query coordinates and in the score threshold.
The threshold is just an extra optimization variable. It never enters the
384-dimensional search. For a nonnegative multiplier vector u, minimizing
the Lagrangian over w gives

    w = w₀ + Aᵀu.

The dual can therefore be written as

    minimize over u ≥ 0    ½ uᵀ AAᵀ u − uᵀ (m 1 − Aw₀).

For a small working set of constraints, factor AAᵀ + εI = LLᵀ with a
Cholesky factorization, adding ε = 10⁻¹⁰ for stability. Solve a nonnegative
least-squares problem with matrix Lᵀ and target L⁻¹(m 1 − Aw₀). This solves
a regularized restricted dual. The implementation starts with the requested
rows and 16 outsiders, adds up to 24 blockers per iteration, and limits
work to 15 iterations. The solver is a way to propose a vector.

**The certificate is simpler than the solver.** Normalize the proposed v
and perform a full scan. If the smallest score inside T exceeds the largest
eligible outside score by more than 10⁻⁶, exactly the rows of T are returned.
This is the actual acceptance check. It does not require the restricted
solution to be optimal for the full problem. If the check fails and the
solver cannot continue, keep DIFF. A second process verifies the ordered
hits of every final query using stable row-order tie breaking.

## What will this cost?

The text index is built once. Its memory is proportional to the postings and
vocabulary of the three channels. A query visits the postings of its terms,
then combines scores for N documents. The dense baseline already needs the
original and DIFF scans. A changed result requires additional full scans and
small matrix solves. A scan of a 384-dimensional float32 index reads about
1,536 N bytes of vector values before accounting for caching.

The method has the same final vector shape as ordinary dense search. Its
end-to-end work and memory usage are higher. Phone latency and memory suitability remain unmeasured.
The [multilingual follow-up](../multilingual/README.md) uses a separate
word stemmer for each language while leaving the geometry unchanged.
