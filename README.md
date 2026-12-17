# Latent Query Expansion

**Can a single 384-dimensional vector improve recall without losing precision or hurting individual queries?**

[Explore the interactive benchmark →](https://ravisankarg.github.io/latent-query-expansion/) · [Research charter](CHARTER.md) · [Code and reruns](experiments/README.md) · [Findings and next study](FINDINGS.md) · [Results CSV](docs/LQE_benchmark.csv)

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

| Baseline | **MiniLM** | Measure what the frozen encoder retrieves on its own.<br>Rank documents by cosine similarity to the original query. | 53.724% | 8.807% | -0.145 | -0.169 | 3.45% | 35 / 70 |
| Baseline | **Rocchio** | The top hits may clarify the intended topic.<br>Add half the mean of five hits, then normalize. | 53.514% | 9.017% | -0.355 | +0.041 | 1.87% | 47 / 38 |
| Baseline | **DIFF** | Consistent feedback should steer the query more strongly.<br>Fit a bounded rotation from five weighted feedback vectors. | 53.869% | 8.977% | +0.000 | +0.000 | 0.00% | 0 / 0 |
| R1 | **Spectral gate** | Common corpus directions can drown out specific matches.<br>Require both corrected queries to support one swap within 6°. | 53.892% | 8.970% | +0.023 | -0.007 | 0.64% | 12 / 13 |
| R1 | **Spectral open** | Test how far suppressing common directions shifts retrieval.<br>Average two corrected directions without limiting swaps. | 48.149% | 8.001% | -5.720 | -0.976 | 15.23% | 88 / 309 |
| R1 | **Local filter** | Lower ranks may reveal shared background features.<br>Filter with two groups from ranks 41–200 and require agreement. | 53.815% | 8.972% | -0.054 | -0.004 | 0.54% | 12 / 11 |
| R1 | **Fisher contrast** | Look for features separating top hits from weaker matches.<br>Require two groups of top hits to support the same swap. | 53.998% | 9.004% | +0.130 | +0.027 | 0.59% | 23 / 12 |
| R1 | **Neighbor distinctiveness** | A match may stand out from its nearest neighbors.<br>Replace rank 15 only if both neighbor groups agree. | 53.894% | 8.982% | +0.025 | +0.005 | 0.20% | 4 / 4 |
| R2 | **SoftCentroid** | Stronger matches deserve more influence on the query.<br>Blend the query equally with three softmax-weighted hits. | 52.547% | 9.186% | -1.322 | +0.209 | 4.58% | 107 / 93 |
| R2 | **Split covariance** | Reliable matches should survive changes in the reference set.<br>Downweight common directions and penalize unstable scores. | 54.297% | 9.112% | +0.428 | +0.135 | 1.58% | 53 / 32 |
| R2 | **Sparse axes** | A few strong components may carry the query’s meaning.<br>Isolate independent components and shrink weak activations. | 53.735% | 9.032% | -0.133 | +0.056 | 1.38% | 33 / 28 |
| R2 | **Graph walk** | Popular documents attract visits from almost anywhere.<br>Compare short walks from strong matches and uniform starts. | 54.164% | 9.070% | +0.295 | +0.093 | 0.94% | 41 / 19 |
| R2 | **Two facets** | One document may explain only part of the query.<br>Score it alone and paired with each other document. | 53.884% | 8.884% | +0.015 | -0.093 | 2.41% | 30 / 49 |
| R2 | **Consensus open** | One extreme score can dominate an average.<br>Swap on any positive median gain across four scaled scores. | 53.871% | 9.027% | +0.002 | +0.050 | 1.63% | 38 / 33 |
| R2 | **Consensus** | A small median gain may hide disagreement.<br>Require a clear gain and at least three of four votes. | 53.918% | 8.980% | +0.050 | +0.004 | 0.94% | 18 / 19 |
| R2 | **Cosine rescue** | Feedback can displace useful original results.<br>Restore a displaced MiniLM hit when three scores support it. | 54.043% | 8.946% | +0.174 | -0.030 | 0.74% | 12 / 15 |
| R2 | **Popularity open** | Some documents resemble much of the corpus.<br>Penalize broad similarity and accept any positive gain. | 53.956% | 8.991% | +0.087 | +0.014 | 1.92% | 30 / 39 |
| R2 | **Popularity guarded** | A popularity penalty can overcorrect a close match.<br>Require the adjusted score to improve by more than 0.04. | 53.796% | 8.988% | -0.073 | +0.012 | 1.58% | 22 / 32 |
| R2 | **Popularity with support** | The original query can check a popularity correction.<br>Require a gain above 0.02 and a cosine loss of at most 0.005. | 53.858% | 8.952% | -0.011 | -0.024 | 0.99% | 11 / 20 |
| R2 | **Reconstruction open** | A document may explain something other candidates miss.<br>Use ridge regression to rank candidates for up to two swaps. | 53.264% | 8.767% | -0.605 | -0.210 | 3.45% | 29 / 70 |
| R2 | **Reconstruction guarded** | A document can help reconstruct the query yet be irrelevant.<br>Require four votes and a gain above 0.025 for one swap. | 53.787% | 8.921% | -0.082 | -0.056 | 0.99% | 8 / 20 |
| R3 | **Deficit vector** | The top results may neglect parts of the query.<br>Rotate up to 5° toward underrepresented dictionary components. | 54.004% | 8.862% | +0.135 | -0.114 | 1.87% | 24 / 38 |
| R3 | **Code cosine** | Shared sparse patterns may reveal hidden matches.<br>Blend signed coefficient cosine with DIFF to choose one swap. | 53.485% | 9.066% | -0.384 | +0.089 | 2.07% | 49 / 42 |
| R3 | **Linear open** | Matching rare query components may signal relevance.<br>Accept any average gain across two learned dictionaries. | 53.990% | 9.043% | +0.121 | +0.067 | 1.38% | 36 / 28 |
| R3 | **Linear guarded** | Rare matches can depend on dictionary initialization.<br>Require both dictionaries to favor the same proposed swap. | 54.017% | 9.045% | +0.149 | +0.068 | 0.84% | 26 / 17 |
| R3 | **Coverage open** | Repeated evidence for one component may add little.<br>Reward gaps in coverage and accept any positive mean gain. | 54.109% | 9.016% | +0.240 | +0.040 | 1.38% | 32 / 28 |
| R3 | **Coverage guarded** | A missing component may be an artifact of one dictionary.<br>Require a clear coverage gain supported by both dictionaries. | 54.056% | 8.989% | +0.187 | +0.012 | 0.74% | 15 / 15 |
| R3 | **Random open** | Test whether learning the dictionary adds value.<br>Use random bases and accept any positive mean coverage gain. | 53.714% | 8.935% | -0.155 | -0.041 | 1.63% | 20 / 33 |
| R3 | **Random guarded** | Agreement alone might explain gains from learned bases.<br>Apply the same coverage thresholds to two random bases. | 53.669% | 8.978% | -0.200 | +0.001 | 0.69% | 8 / 14 |
| R3 | **Coverage minimax** | An average can hide a poor score from one dictionary.<br>Choose the swap with the strongest worst-case coverage gain. | 54.164% | 8.982% | +0.296 | +0.006 | 0.69% | 13 / 14 |
| R3 | **Joint support** | A useful addition might improve both match and coverage.<br>Require both gains across both learned dictionaries. | 53.859% | 8.949% | -0.010 | -0.028 | 0.44% | 5 / 9 |
| R4 | **Ridge denoiser** | A partial query might reveal its source vector.<br>Learn a linear repair and blend it with DIFF. | 53.335% | 8.861% | -0.534 | -0.116 | 2.56% | 29 / 52 |
| R4 | **Mask open** | Missing components can simulate an incomplete query.<br>Learn to recover the source and swap on any gain. | 53.679% | 8.834% | -0.190 | -0.142 | 2.46% | 20 / 50 |
| R4 | **Mask guarded** | Synthetic calibration may flag risky source replacements.<br>Require the masked model to clear its calibrated margin. | 53.679% | 8.834% | -0.190 | -0.142 | 2.46% | 20 / 50 |
| R4 | **Mask wide** | A single swap may leave several useful candidates behind.<br>Allow up to three positive swaps from the masked model. | 52.921% | 8.677% | -0.948 | -0.299 | 6.06% | 56 / 123 |
| R4 | **Dense guarded** | Test whether sparse features help recover masked sources.<br>Train on masked queries using only dense geometric features. | 53.626% | 8.811% | -0.243 | -0.166 | 2.56% | 17 / 52 |
| R4 | **Noise guarded** | Test whether the pattern of missing components matters.<br>Train on random noise at the same source angle. | 53.857% | 8.965% | -0.012 | -0.011 | 0.54% | 11 / 11 |
| R4 | **Agreement** | Different training signals can expose fragile decisions.<br>Require a gain above 0.010 under all three rankers. | 53.888% | 8.928% | +0.020 | -0.048 | 0.59% | 5 / 12 |
| R4 | **Selective** | Reserve changes for unusually confident predictions.<br>Require a probability gain above the 90th percentile. | 53.884% | 8.954% | +0.015 | -0.022 | 0.30% | 2 / 6 |

### What comes next

The proposed fifth round learns from several related documents per synthetic query. Test it against single-source and shuffled-group controls on fresh real queries before recommending it. [Read the study design and limitations →](FINDINGS.md)

### Explore the evidence

- [All configurations](docs/LQE_benchmark.csv) include main-test confidence intervals, wins, ties, losses, per-corpus scores and the stress check.
- [Aggregate experiment outputs](data/) include measured ranking summaries and separately labeled diagnostic bounds. [Rerun instructions](experiments/README.md) specify the local inputs required. This repository omits the source embeddings, individual query data and judgments.
- [Scoring rules](CHARTER.md) explain equal corpus weighting and why a higher macro recall can coexist with more query losses than wins.

### Rebuild the site

Run `python3 tools/build.py` at the root after changing the aggregate CSV, method descriptions or page templates. The Python standard library is sufficient. Commit the generated README and docs files. The site is a standalone HTML file and works offline. GitHub Pages serves the `docs` folder on `main`.

Run `python3 tools/validate.py` to compare all measured rows to the archived tables. Run `node tools/check_site.js` for the offline checks covering filtering, sorting, method details and CSV integrity.
