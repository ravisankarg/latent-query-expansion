# Round 5 · Focused text and vector retrieval

**Main result** · Focused gained **5.581 percentage points of Recall@15** and
**0.560 points of Precision@15** over DIFF. It lost hits on **13 of 2,029**
queries. It was the only method in this round to meet all three main-test
thresholds. Both means improved on every original corpus.

**Scope** · This track permits the current query and indexed document text.
The frozen encoder is
[sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42).
We average the token states selected by the attention mask and normalize
the result. There is no task training. Every result comes from one normalized vector
searched against the unchanged 384-dimensional index. The text scores
supply additional information beyond the original [vector-only charter](../../CHARTER.md).
A vector-only control gained 0.327 points and missed the target.

[Research notebook](JOURNAL.md) · [Worked example and derivation](MATH.md) ·
[Single-query implementation](focused.py) ·
[Full results](../../data/round-05/results.csv) · [Cutoff and angle checks](../../data/round-05/diagnostics.csv)

## The result in context

| Measure | DIFF | Focused | Difference | 95% paired interval for the change |
|---|---:|---:|---:|---:|
| Macro Recall@15 | 53.869% | 59.450% | +5.581 pp | +4.216 to +7.021 pp |
| Macro Precision@15 | 8.977% | 9.537% | +0.560 pp | +0.401 to +0.734 pp |

The observed recall increase is **10.36% relative**. The interval supports a
positive change but includes gains below five points. The results describe
these public test sets. The 20,000 paired bootstrap draws resample query
rows within corpora. They treat repeated query texts as separate observations
and do not adjust for multiple comparisons or repeated benchmark use.
Grouping duplicate texts for resampling gives a similar recall interval
of +4.206 to +7.035. A [shuffled gallery rerun](../../data/round-05/shuffle.csv)
also passed with +5.605 recall points and 12 losses.

| Evaluation | Queries | Δ Recall@15 | Δ Precision@15 | Wins / ties / losses vs DIFF | Loss rate | Losses vs MiniLM |
|---|---:|---:|---:|---:|---:|---:|
| NFCorpus | 323 | +0.612 | +0.557 | 21 / 296 / 6 | 1.858% | 17 |
| SciFact | 300 | +15.278 | +1.067 | 50 / 248 / 2 | 0.667% | 3 |
| ArguAna | 1,406 | +0.853 | +0.057 | 17 / 1,384 / 5 | 0.356% | 17 |
| **Main** | **2,029** | **+5.581** | **+0.560** | **88 / 1,928 / 13** | **0.641%** | **37** |
| Stress | 3,716 | +8.733 | +0.896 | 326 / 3,352 / 38 | 1.023% | 172 |
| SCIDOCS transfer | 1,000 | +3.293 | +1.087 | 186 / 769 / 45 | 4.500% | 52 |

**Where the gain came from.** SciFact contributes 91.25% of the main recall
gain. The main loss rate passes the pooled limit. NFCorpus exceeds 1% on its
own. The stress check misses the limit by one query. It reuses the original
collections and cannot establish out-of-domain performance.

**Transfer to a new corpus.** On SCIDOCS, the unchanged policy raised
recall from 17.668% to 20.962% and precision from 5.813% to 6.900%. The
95% paired intervals for these changes were +2.612 to +3.977 points and
+0.860 to +1.313 points. Both means improved, but the gain and loss rate
missed the full target. The transfer set covers 25,657 documents and 1,000
queries. It stays separate from the original main and stress scores.
Only the first family, including the primary method, ran on this set.

**Geometry matters.** 178 main queries moved more than 15° from DIFF. The
largest angle was 36.96°. The main experiment follows the charter's exact
single-vector requirement without an angle cap. Substituting DIFF beyond
the 15° cap used in some earlier experiments gives +3.149 recall points.
Ten projection failures in Focused reverted to DIFF and remain in the scores.

![All 14 new configurations compared with DIFF. Only Focused clears the three thresholds.](../../data/round-05/comparison.svg)

## How Focused works

Imagine the encoder finds the general subject of a question but overlooks
the short name of an important substance. It is reasonable to rescue a
document that mentions that name together with several other clues.
One repeated word in a long document is much weaker evidence.

1. Retrieve the first five MiniLM hits and compute the repository's DIFF
   vector. Keep the first five DIFF results in the final set.
2. Build corpus posting lists for English Snowball stems, within-word
   character four-grams and adjacent stem pairs. Use the same calculation
   for every corpus. Each distinct query stem with information of at least
   1.5 nats contributes once. Its weight is log((N+1)/(df+0.5)), where
   N is the indexed row count and df counts documents containing the stem.
3. Let S be the sum for in-vocabulary query stems and n the eligible row count.
   Keep DIFF if S is below 2 log n. An outsider needs at least two informative
   matches whose combined weight reaches both 0.75 log n and a quarter of S.
4. Scale each lexical channel by its maximum. Combine stem BM25 (50%), matched
   information (20%), character BM25 (20%) and pair BM25 (10%). The dense
   score mixes DIFF and original cosine 70/30, locating the median at zero
   and the maximum at one. Combine lexical and dense scores 60/40. Give
   incumbents a 0.05 advantage and keep the best eligible set of 15.
5. Solve the linear separation problem in [vector.py](vector.py) and verify
   membership with an exact scan. Preserve DIFF on failure. The returned
   order is the dense ordering, with stable ties by row. The prefix is
   protected as a set, so internal order can change.

The name of the dataset, document positions, metadata, prior queries and
judgments never contribute to relevance scores. IDs only support self-exclusion,
evaluation joins and auditing. Text includes the indexed title and body.
Lexical evidence can include material beyond MiniLM's 128-token window.
There is no encoder training, reranking model or new document embedding at
query time. A text index and projection work are required. Mobile latency and storage budgets remain unmeasured.
The [multilingual follow-up](../multilingual/README.md) uses separate
language-specific stemmers and reports the no-stemming comparison.

## Run a worked example

Install system Snowball (`libstemmer0d` on Debian or Ubuntu), NumPy and
SciPy. Run `python demo.py` from this directory. The script constructs a
64-document gallery, checks the returned order by a full scan and prints
each clue count, threshold and rank change. No model or data download is
needed. Run `python demo.py --json` to regenerate the
[three recorded examples](../../data/round-05/demo.json) for the website.

## Use with your own frozen vectors

From this directory, pass a unit float32 document matrix, its aligned texts,
and the current query in both forms. The index needs at least 32 rows.
Omit the optional row argument unless the query is also in the gallery.

```python
from focused import Focused

search = Focused(document_vectors, document_texts)
expanded_vector, rows = search.expand(query_vector, query_text, omit=-1)
```

The short entry point reproduced the same float32 vectors and ordered
results on all 6,745 queries in [replay.py](replay.py). The independent
audit checked 131,645 method-query rankings across both families, including
the repeated controls. Every final ranking matched the exact scan.
Use a single search thread per process. The system stemmer is shared within a process.
Query scoring never needs access to the scorer, the encoder checkpoint,
the BEIR archives or any other queries.

## Reproduction

Rerun from this directory on Linux with Python 3.10.22, NumPy 2.2.6,
SciPy 1.15.3 and Snowball libstemmer0d 3.0.1. Snapshot preparation also uses
PyTorch 2.8.0, Transformers 4.56.2, tokenizers 0.22.2 and safetensors 0.6.2.
The measured snapshot used CPU float32 inference with six threads and batches
of 32. Frozen inference works offline once the inputs have been downloaded.

```bash
# Check the archived release without downloading data or installing packages.
python3 check_results.py

# In a fresh Python environment with libstemmer installed
python -m pip install numpy==2.2.6 scipy==1.15.3 torch==2.8.0 transformers==4.56.2 tokenizers==0.22.2 safetensors==0.6.2
bash run.sh "$HOME/lqe-round5-run"
```

The driver uses a fresh work directory outside the checkout. It verifies
[download hashes](downloads.json), reconstructs the snapshot, removes exact
normalized main-query repeats from the stress splits, writes all predictions,
runs the separate audit and exports aggregate results into the work directory's
`report/`. Keep assertions enabled. The diagram can be regenerated separately
with `python plot.py` and Matplotlib. No text, judgment files or individual
query outputs belong in version control.

The original vectors were unavailable. All three reconstructed references
match the published recall and precision values within 0.000001 percentage
points on each main corpus and on the two aggregate comparisons. This is
aggregate agreement on a new snapshot. It cannot establish that every
original row or vector was identical. Differences across BLAS, CPU and
library versions may change ties. The split and output hashes are in the
[run manifest](../../data/round-05/manifest.json).

[First comparison](PLAN.md) and [second comparison](competition.md) record
the locally fixed hypotheses. All 14 experimental configurations are shown,
including the failures. Both families were specified before the first
experimental score table was opened. These local source hashes do not
constitute an independent preregistration.
