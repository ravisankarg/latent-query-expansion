# Research charter

**Can corpus geometry recover relevant documents that a frozen text encoder missed, without sacrificing precision or harming more than a few queries?** The intended setting is on-device search with an existing vector index.

## A win must meet all three criteria

| Criterion | DIFF reference | Required on the main test |
|---|---:|---:|
| Dataset-macro Recall@15 | 53.868865% | More than 5.00 absolute points higher |
| Dataset-macro Precision@15 | 8.976610% | At least the DIFF score |
| Queries losing a judged hit vs DIFF | Reference | Fewer than 1%, at most 20 of 2,029 |

A query loses when its top 15 contains fewer judged positives than DIFF's. Report regressions versus the original encoder separately. Changing the order or replacing one positive with another can leave the count unchanged. This measure captures only one form of query drift.

## Expanded inputs in Round 5

The [text and vector study](experiments/round-05/PLAN.md) additionally allows current query text and the full text of each indexed document. All three main criteria above and the single-vector requirement still apply. The encoder stays frozen. The rules permit corpus scans, including word statistics, and disallow corpus-specific rules or training on relevance labels. The final rotation from DIFF has no angle limit. The [multilingual tests](experiments/multilingual/PLAN.md) specify a stemmer by language and keep the same decision rule. They are reported separately from the main English result.

## What the algorithm sees in the original vector-only study (Rounds 1–4)

- The current 384-dimensional query and the corpus of document vectors from the frozen [multilingual MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) encoder. A full corpus scan is allowed.
- A single expanded vector must reproduce its top 15 through exact search in the original index. Changes to this requirement must be reported separately.
- Rounds 1–3 use unlabeled vector operations, including corpus statistics and dictionary learning. Round 4 additionally permits synthetic training pairs generated from the document vectors alone. Each round's original plan remains in its source folder.
- No raw text, lexical scores, metadata features, other encoders, re-encoding, user history, other real queries, external training pairs or human relevance judgments enter ranking, fitting, calibration or method selection. IDs serve only self-exclusion, evaluation and auditing.

## How we measure

| English BEIR test split | Documents | Queries |
|---|---:|---:|
| NFCorpus | 3,633 | 323 |
| SciFact | 5,183 | 300 |
| ArguAna | 8,674 | 1,406 |
| **Total** | **17,490** | **2,029** |

A judgment above zero counts as a positive. Unjudged documents receive no credit. Per query, recall divides the number of positives retrieved by the number of known positives. Precision divides the same numerator by 15. Average queries inside each corpus, then give each corpus equal weight. Wins, ties, losses and regression rates pool individual queries. Thus more losses than wins can coexist with a small positive change in macro recall.

The additional check uses 3,716 queries. Pool the 323 NFCorpus development and 2,586 NFCorpus training examples first, then give that pool and the 807 SciFact training examples equal weight. Here, these names identify historic splits used for scoring. The Round 1 neighbor follow-up was evaluated on the main test only.

## Evidence standard

Fix ranking policies before scoring. Keep evaluation labels separate, report failures, and distinguish measured scores from upper bounds computed after ranking. For each method, report 95% paired percentile intervals from 20,000 bootstrap resamples of queries within corpora. The intervals are unadjusted for multiple comparisons. Test queries recur across rounds. Confirm promising findings on independent data before asserting generalization, multilingual performance or safety for production use.

[Results and method index](README.md) · [Experiments](experiments/README.md) · [Findings and next study](FINDINGS.md)
