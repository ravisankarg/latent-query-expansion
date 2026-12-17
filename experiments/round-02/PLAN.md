# Round 2 · fixed test plan

Keep the charter and split weighting from the first experiment. The three public tests and additional partitions are familiar. This is exploratory work. The new methods have no access to text, human judgments, hints about the corpus name or other queries. Local hashes record the fixed choices before scoring. No changes to the methods after the scores are seen.

## Primary method

Consensus. Compare DIFF's ranks 11–15 with 105 additional cosine candidates. Give each candidate four scores. Normalize each score's dispersion to DIFF on this query. Use the median of the four centered, scaled scores. Pick the highest-scoring outsider and lowest-scoring eligible incumbent. Propose at most one exchange. Require a median-score advantage above 0.010 and at least three individual advantages above 0.003. These are heuristic margins, with no claim of 1% statistical control.

## Comparisons

- Reproduce the existing MiniLM, Rocchio and DIFF results. Add SoftCentroid with the published default three anchors, 0.5 mixing and 0.05 temperature.
- The four scores are split covariance, sparse independent components, a query-conditioned residual graph walk and a two-facet marginal likelihood. Test each alone with a single positive-margin swap, and the same median rule without the guard.
- Cosine rescue restricts the median rule to documents removed from the original MiniLM top 15 by DIFF, exchanged only for an item promoted by DIFF. Require three votes and positive aggregate margin.
- Every swap must pass the single-vector projection and exact membership check. Full scans verify every final list. All failures revert to DIFF. Do not use training judgments to choose thresholds.
- Compare macro recall and precision, paired 95% bootstrap intervals, pooled and per-dataset losses against DIFF and original cosine. Evaluate on all 2,029 test and 3,716 stress queries separately. Include measured gains and losses before and after the primary guard.
- After freezing predictions use labels to calculate the ideal gain if one could choose among nominated outsiders with perfect abstention and the best free slot at DIFF ranks 11–15. Compare one, two, five, ten, fifteen, thirty, forty-five and all 105 nominations in each ranking. Report the pooled ceiling of the proposed top choices. These upper bounds deliberately relax projection feasibility. They never supply documents to the ranker.
