# Latent Query Expansion

**Focused gained 5.581 percentage points of Recall@15 with no drop in mean Precision@15.** It was the only one of 17 Round 5 configurations to meet all three criteria on the main English BEIR test. The comparison is against DIFF with five feedback documents.

[Explore the results →](@@PAGE@@) · [Try the worked example](@@PAGE@@#demo) · [Method and code](experiments/round-05/README.md) · [Multilingual tests](experiments/multilingual/README.md) · [Research notebook](experiments/round-05/JOURNAL.md)

| English test | DIFF | Focused | Change |
|---|---:|---:|---:|
| Recall@15 | 53.869% | 59.450% | +5.581 pp |
| Precision@15 | 8.977% | 9.537% | +0.560 pp |
| Queries with fewer hits than DIFF | — | 13 / 2,029 | 0.641% |

**What changed?** Round 5 allows current query and document text alongside the frozen vectors. Focused uses rare word matches to find candidates the encoder missed. It protects DIFF’s first five hits, requires multiple distinct clues and accepts an update only when one normalized vector retrieves the chosen 15 by exact search. [Full calculation](experiments/round-05/MATH.md) · [Single-query function](experiments/round-05/focused.py) · [Round 5 CSV](docs/LQE_round_5.csv)

**Training required?** None. We used [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42), 384 dimensions, masked mean pooling at up to 128 tokens and unit normalization. The lexical index reads full text. Building posting lists and scanning vectors takes extra memory and computation.

**Where does it work?** The headline averages NFCorpus, SciFact and ArguAna equally. All three datasets improved in both metrics, with 91% of the recall gain coming from SciFact. The paired 95% interval for recall gain is +4.216 to +7.021 points. On the stress splits, 38 of 3,716 queries lost hits, one over the limit. On SCIDOCS, recall rose 3.293 points and precision rose 1.087 points, with 45 of 1,000 queries worse. The original embeddings were unavailable. A reconstructed snapshot reproduced the archived reference means within 0.000001 percentage points.

### Multilingual question-to-passage tests

[Seven MTEB test splits](data/multilingual/mteb.csv) across Arabic, French, German, Hindi, Spanish and Tamil gained **16.303 recall points** and **1.087 precision points** over DIFF. The loss rate was **0.450%** (107 of 23,760). A separate [Norwegian NorQuAD test](experiments/multilingual/README.md) gained 11.864 and 0.791 points respectively, with no losses in 472 questions. Every test passed individually. The Norwegian experiment used the original LTG contexts after the MTEB conversion failed a document-ID check.

Every language has its own Snowball stemmer. The [paired comparison](data/multilingual/stemming.csv) shows that stemming helped Tamil and Arabic, while Spanish and both Hindi tests did better without it. The method kept the same thresholds on all eight splits. Each question searches passages in its own language. [Compare stemming on and off](@@PAGE@@#stemming) · [Interactive results](@@PAGE@@#multilingual) · [All eight tests](docs/LQE_multilingual.csv) · [Language code](experiments/multilingual/analyzer.py)

### Run a query without downloading a model

In a fresh Python 3.10 environment with system Snowball installed (`libstemmer0d` on Debian or Ubuntu), run these commands from the repository root.

```bash
python -m pip install numpy==2.2.6 scipy==1.15.3
python experiments/round-05/demo.py
python experiments/round-05/check_results.py
python experiments/multilingual/check_multilingual.py
```

The [synthetic example](experiments/round-05/demo.py) shows why three distinct clues can move a guide from rank 25 to 15 while repeating one clue leaves the list unchanged. To search your own JSON array of documents, use the [local text search command](experiments/README.md#run-focused-on-your-own-text). Add [`--compare-stemming`](experiments/README.md#compare-stemming-on-your-own-documents) to see both top-15 lists and which documents changed. For full runs, use the [English reproduction guide](experiments/round-05/README.md) and [language-specific setup](experiments/multilingual/README.md).

### Original vector-only benchmark · Rounds 1–4

[Interactive archive →](@@PAGE@@vector-only.html) · [Original charter](CHARTER.md) · [Code and reruns](experiments/README.md) · [Findings and next study](FINDINGS.md) · [Rounds 1–4 CSV](docs/LQE_benchmark.csv)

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
