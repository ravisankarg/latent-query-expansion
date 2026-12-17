# Findings and next study

## What survived the comparison?

Of 36 experimental configurations, 18 raised observed Recall@15, 12 also preserved Precision@15, and seven also stayed below 1% pooled degradation on the main test. None beat DIFF by more than five recall points. No main-test 95% interval for an experimental recall change lay entirely above zero. Of the seven with positive changes and both safeguards, six were stress-tested and all six exceeded the 1% regression limit there. The neighbor follow-up lacks a stress result.

| Main-test candidate | Δ recall | Δ precision | Main losses | Stress losses |
|---|---:|---:|---:|---:|
| Split covariance | +0.428 pp | +0.135 pp | 32 / 2,029 | 159 / 3,716 |
| Graph walk | +0.295 pp | +0.093 pp | 19 / 2,029 | 125 / 3,716 |
| Coverage minimax | +0.296 pp | +0.006 pp | 14 / 2,029 | 45 / 3,716 |

## What each round taught us

**01 · Restricting the update can limit damage.** Fisher contrast gained 0.130 points over DIFF. Among 792 changed result sets, 757 tied on judged hit count. On the extra queries it lost 0.124 recall points. Even perfect selection of any 15 items from the seven original lists could gain only 3.937 points. This ceiling applies only to the original seven lists, before the neighbor follow-up.

**02 · Candidate selection is a separate problem from vector projection.** Split covariance yielded the largest measured recall increase. Its successful changes added 0.994 points and losses cost 0.566. Even a perfect veto on harmful changes would leave the gain below one point. A separate test of the first ten outsiders from each of eight orderings verified 34,673 out of 41,384 attempted one-document swaps as exact single-vector rankings. A selector with all judgments could have gained 6.875 points among those verified options. This is an evaluation-only bound. No deployed method gets that information.

**03 · Sparse matching contains a signal, with limits.** In a post-hoc test of 1,416 triplets from 417 eligible queries, a missed positive was compared with its nearest higher- and lower-scoring neighbors without positive judgments, both within 0.005 DIFF cosine. The linear sparse score favored the positive in 63.16% of comparisons, versus 54.99% for missing-component coverage. The averages weight each corpus equally. These are conditional comparisons. Under a separate one-swap calculation, even a perfect selector restricted to a 0.030 score gap could gain only 4.624 recall points.

**04 · Source recovery transferred poorly.** Mask guarded gained 5.436 points on masked synthetic queries but lost 0.190 recall points and 0.142 precision points on the real test. It improved 174 of 570 available opportunities on masked queries and 20 of 477 on real ones. Here an opportunity means the candidate pool contained a missed positive and a bottom-five slot lacked a positive judgment. The real loss rate was 2.46%. The synthetic target is one originating document. Several documents can answer a real query.

## Round 5 proposal · Multi-positive synthetic training

**Status — untested.** Keep DIFF as the comparison. The next study asks whether a query made from features shared by several related documents can teach a better ranking policy than one made from a single source.

1. Split near-duplicate groups before generation and reserve fresh evaluation queries. Build small document neighborhoods using only permitted corpus vectors.
2. Form a query from sparse directions shared by several members. Treat their membership as provisional supervision. Mine hard alternatives at similar cosine scores, including from adjacent neighborhoods.
3. Compare a multi-positive objective against a single-source learner with the same candidates, features, data budget and projection rules. Include a shuffled-group control. Check which useful incumbents are ejected.
4. Freeze candidates and decisions before scoring. Stratify gains by DIFF score gap and distinguish hits restored from original MiniLM from hits missed by both baselines. Report per-domain losses and uncertainty as well as aggregate metrics.
5. Apply the [original three acceptance criteria](CHARTER.md) to real queries. Synthetic source recovery remains a diagnostic. A fresh test is required before recommending production use.

[Method index](README.md) · [Experiment code](experiments/README.md) · [Aggregate scores](data/BEIR_rounds_1_to_4.csv)
