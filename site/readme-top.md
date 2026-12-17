# Latent Query Expansion

**Can a single 384-dimensional vector improve recall without losing precision or hurting individual queries?**

[Explore the interactive benchmark →](@@PAGE@@) · [Research charter](CHARTER.md) · [Code and reruns](experiments/README.md) · [Findings and next study](FINDINGS.md) · [Results CSV](docs/LQE_benchmark.csv)

We evaluated 36 experimental configurations against three shared baselines on the same frozen multilingual MiniLM embeddings. Of the 36, **18** improved observed recall, **12** also preserved precision, **7** also stayed below 1% pooled degradation and **0** achieved the five-point goal. No experimental recall gain had a main-test 95% paired interval entirely above zero.

| Benchmark | Scope |
|---|---|
| [BEIR](https://github.com/beir-cellar/beir) | NFCorpus, SciFact and ArguAna · 17,490 documents · 2,029 test queries |
| Additional check | 3,716 more queries from NFCorpus and SciFact · 35 of 36 variants evaluated |
| Reference | DIFF with five feedback items · 53.869% Recall@15 · 8.977% Precision@15 |
| Success criteria | More than +5.00 recall points · no precision drop · fewer than 1% of queries worse than DIFF |
| Inputs | One query embedding and the document matrix · synthetic corpus pairs allowed from Round 4 |
| Output | One normalized query whose top 15 is verified by an exact scan |

### Four experiments

1. [Directional correction](experiments/round-01/PLAN.md) — Fisher contrast gained 0.130 recall points, with 12 of 2,029 queries worse than DIFF.
2. [Corpus structure](experiments/round-02/PLAN.md) — split covariance delivered the largest observed gain, +0.428 points, but 1.58% of queries lost hits.
3. [Sparse components](experiments/round-03/PLAN.md) — ordinary sparse matching outperformed missing-component weighting on a separate near-tie diagnostic.
4. [Synthetic pairs](experiments/round-04/PLAN.md) — the primary masked model gained 5.436 points on synthetic source recovery but lost 0.190 recall points on real queries.

### Method index

The first line of each explanation gives the intuition. The second describes the operation. R and P refer to recall and precision at 15. Deltas are percentage points versus DIFF. **Worse** counts the fraction of queries with fewer judged positives. W / L gives the corresponding wins and losses. A method's internal score gain can justify an exchange without improving measured recall. Rounds include controls and follow-up experiments.

| Group | Method | Intuition and operation | R@15 | P@15 | Δ R | Δ P | Worse | W / L |
|---|---|---|---:|---:|---:|---:|---:|---:|
