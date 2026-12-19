# Multilingual follow-up · Short questions to passages

We tested the English [Focused decision rule](../round-05/README.md) on
**24,232 questions, 18,541 passages and seven additional languages**. Each
question searches passages in the same language. We used one index per
split, one Snowball algorithm per language, the same encoder and the same
thresholds. No training or language-specific score calibration was performed.

[Full table](../../data/multilingual/multilingual.csv) · [Seven MTEB splits](../../data/multilingual/mteb.csv) · [Paired stemmer comparison](../../data/multilingual/stemming.csv) · [Plan](PLAN.md) · [Source files and revisions](sources.json)

## Results against DIFF

**All eight splits cleared all three thresholds individually.** The seven
MTEB splits gained **16.303 recall points** (95% paired interval +15.624 to
+16.984) and **1.087 precision points** (+1.042 to +1.133). Of 23,760 questions,
3,667 improved, 19,986 tied and 107 lost hits. The pooled loss rate was
0.450%. Including the separate LTG conversion gives **+15.748 recall points,
+1.050 precision points** and 107 losses in 24,232 questions (0.442%).

The first two rows summarize overlapping samples. The eight individual rows
below them are each a complete test split. Arrows show DIFF → Focused at 15.
All deltas use percentage points.

| Sample | Questions | Passages | Recall (%) | Δ R | Precision (%) | Δ P | Wins / losses | Loss rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Seven MTEB splits** | 23,760 | 18,342 | 55.506 → 71.809 | +16.303 | 3.701 → 4.789 | +1.087 | 3,667 / 107 | 0.450% |
| **All eight** | 24,232 | 18,541 | 58.764 → 74.512 | +15.748 | 3.918 → 4.969 | +1.050 | 3,723 / 107 | 0.442% |
| MLQA · Arabic | 5,333 | 4,646 | 51.575 → 68.657 | +17.082 | 3.439 → 4.578 | +1.139 | 935 / 24 | 0.450% |
| FQuAD · French | 400 | 269 | 82.000 → 94.500 | +12.500 | 5.467 → 6.300 | +0.833 | 50 / 0 | 0.000% |
| MLQA · German | 4,513 | 4,053 | 62.427 → 72.576 | +10.148 | 4.164 → 4.841 | +0.677 | 493 / 35 | 0.776% |
| IndicQA · Hindi | 1,544 | 261 | 55.084 → 73.964 | +18.880 | 3.674 → 4.935 | +1.261 | 293 / 1 | 0.065% |
| MLQA · Hindi | 4,916 | 4,099 | 55.350 → 71.644 | +16.294 | 3.691 → 4.778 | +1.086 | 830 / 29 | 0.590% |
| MLQA · Spanish | 5,251 | 4,761 | 66.578 → 76.452 | +9.874 | 4.439 → 5.097 | +0.659 | 536 / 17 | 0.324% |
| IndicQA · Tamil | 1,803 | 253 | 15.530 → 44.870 | +29.340 | 1.035 → 2.991 | +1.956 | 530 / 1 | 0.055% |
| LTG NorQuAD · Norwegian | 472 | 199 | 81.568 → 93.432 | +11.864 | 5.438 → 6.229 | +0.791 | 56 / 0 | 0.000% |

**How to read precision.** An [independent check of the raw files](verify_scores.py)
found 24,219 questions with one judged positive, 12 with two and one with
three. It also verified text order, both scores, wins and losses for each
method on every split.
With one positive, precision at 15 can only be 0 or 1/15, even for a perfect
hit. Both metrics mainly measure whether the passage was found. In particular, 74.512% recall here
cannot be compared directly to the absolute English score.

**Where the gains came from.** Among the 3,723 incoming judged hits across
all eight splits, 242 were present in MiniLM’s original 15 and dropped by
DIFF. The other 3,481 were missing from both lists. No projection failed.
There was no angle cap. The vector moved more than 15° from DIFF on 9,356
queries. These results use the text and vector inputs allowed in Round 5.

## Does stemming help?

[Explore the paired measurements by language](https://ravisankarg.github.io/latent-query-expansion/#stemming)
or [run the comparison on your own documents](../README.md#compare-stemming-on-your-own-documents).

The next table compares Focused to itself with stemming disabled. Positive
deltas favor stemming. Wins and losses in this table use **the unstemmed
method** as the reference. Each confidence interval comes from per-question
paired differences, so it directly measures the effect of changing the
analyzer.

| Sample | Unstemmed R@15 | Stemmed R@15 | Δ R | 95% interval for Δ R | Δ P | Wins / losses |
|---|---:|---:|---:|---:|---:|---:|
| **Seven MTEB splits** | 71.722% | 71.809% | +0.087 | -0.332 to +0.505 | +0.005 | 778 / 751 |
| **All eight** | 74.383% | 74.512% | +0.129 | -0.268 to +0.522 | +0.008 | 783 / 754 |
| MLQA · Arabic | 65.704% | 68.657% | +2.953 | +2.231 to +3.694 | +0.196 | 280 / 123 |
| FQuAD · French | 93.500% | 94.500% | +1.000 | -0.250 to +2.500 | +0.067 | 6 / 2 |
| MLQA · German | 71.822% | 72.576% | +0.753 | +0.155 to +1.329 | +0.050 | 108 / 74 |
| IndicQA · Hindi | 78.335% | 73.964% | -4.372 | -5.699 to -3.076 | -0.294 | 22 / 90 |
| MLQA · Hindi | 72.905% | 71.644% | -1.261 | -1.892 to -0.651 | -0.084 | 93 / 155 |
| MLQA · Spanish | 78.357% | 76.452% | -1.904 | -2.571 to -1.257 | -0.127 | 104 / 204 |
| IndicQA · Tamil | 41.431% | 44.870% | +3.439 | +1.664 to +5.214 | +0.229 | 165 / 103 |
| LTG NorQuAD · Norwegian | 93.008% | 93.432% | +0.424 | -0.636 to +1.695 | +0.028 | 5 / 3 |

**The evidence for stemming depends on the language.** Tamil and Arabic had
the largest gains. The unstemmed control did better on both Hindi tests and
on Spanish. The eight-split difference was only +0.129 recall points, with an
interval that includes zero. Against DIFF, the stemmed policy lost hits on
107 questions and the control lost hits on 144. Both passed in aggregate.
We retained the same fixed language policy everywhere. Selecting the better
option per test split would use test labels to choose a method.

## Why a separate stemmer?

In German, *Häuser* and *Haus* should be allowed to match. In Hindi, removing
the combining marks inside *किताबों* before stemming would break the word
into pieces. Each index applies NFKC normalization and case folding, then
keeps letters, digits and attached combining marks together. The selected
Snowball algorithm processes unigrams and adjacent word pairs for both
queries and documents. Words shorter than three characters and tokens with
digits keep their original normalized form. Character four-grams always use
unstemmed tokens. An unsupported language raises an error.

| Language argument | Word | Output from the tested stemmer |
|---|---|---|
| `arabic` | المدارس | مدارس |
| `french` | maisons | maison |
| `german` | Häuser | haus |
| `hindi` | किताबों | किताब |
| `norwegian` | bøkene | bøk |
| `spanish` | jardines | jardin |
| `tamil` | மரங்கள் | மரங் |

These are matching keys. A stem can be shorter than a dictionary word. The
same key can join related words or collapse words with different meanings.
It also changes document frequencies and which words count as informative.
The paired control measures the resulting change in retrieval, with the
Unicode tokenizer and every other part of the search held fixed.

## Use with a language-specific index

To run on raw text, see the [local search command](../README.md#run-focused-on-your-own-text).
From this folder, supply aligned document text and 384-dimensional unit
float32 vectors. Build one index per language, with one search thread
per process. Both Hindi tasks use the same algorithm. No language detector
or mixed-language index was tested. For the original English experiment use
[Focused](../round-05/focused.py), which retains its English analyzer.

```python
from analyzer import LocalizedFocused

index = LocalizedFocused(document_vectors, document_texts, 'tamil')
vector, rows = index.expand(query_vector, query_text)
```

The class inherits the original `expand` implementation. It returns a unit
vector and 15 ordered zero-based row indices. Passing `use_stemmer=False`
at construction runs the paired control. There is no hidden English fallback.

## What was measured?

* Primary tests use all same-language test questions and passages in the
  selected MTEB conversions of [MLQA](https://huggingface.co/datasets/mteb/MLQARetrieval),
  [IndicQA](https://huggingface.co/datasets/mteb/IndicQARetrieval) and
  [FQuAD](https://huggingface.co/datasets/mteb/FQuADRetrieval).
* An additional Norwegian experiment uses the original [LTG NorQuAD](https://huggingface.co/datasets/ltg/norquad)
  public test from [Ivanova et al.](https://aclanthology.org/2023.nodalida-1.17/).
  [Conversion](convert_qa.py) retains all 472 questions and uses 199 unique
  stripped contexts as the retrieval gallery. Each original context is the
  positive passage for its question. Answer spans are ignored.
* The original [MTEB Norwegian conversion](https://huggingface.co/datasets/mteb/NorQuadRetrieval)
  failed the scoring input check. Of 2,048 positive links, 490 point to 280
  missing document IDs. Thirteen questions had no reachable positive. The
  initial run stopped before computing method scores. We excluded this entire
  conversion, kept the seven intact MTEB splits as a separate group and added
  the LTG test. A fresh ranking run reproduced all seven original prediction
  files byte for byte. See the [initial protocol](https://github.com/ravisankarg/latent-query-expansion/tree/39fcb1e361face2f79c26232047e903f88ebcd4d/experiments/multilingual),
  [integrity check](audit_exclusion.py) and [counts](../../data/multilingual/exclusion.json).
* Inference uses [frozen MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42),
  masked mean pooling up to 128 tokens, unit normalization and the text field
  alone. Lexical matching uses the full passage. Mean question lengths range
  from 41 to 59 characters and mean passage lengths from 214 to 2,551.
  The [manifest](../../data/multilingual/manifest.json) includes counts, lengths
  and input, prediction and ranking-code hashes.
* We compared MiniLM, DIFF, Focused and the unstemmed control. Each Focused
  prediction matched a second call through the reusable entry point. An
  independent exact scan verified all **96,928 method–question rankings**
  before scoring. Identical vectors within a question share a scan. Rankers
  never read relevance judgments. Positive grades count as hits. Recall
  divides hits by known positives and precision divides hits by 15.
* Means weight each split equally. The two Hindi splits have equal weight to
  the other splits. Query wins, ties and losses are pooled counts. We used
  20,000 paired bootstrap draws within each split. MLQA languages share some
  underlying questions. The intervals ignore this dependency and multiple
  comparisons. Small galleries can make rank 15 relatively easy. These
  results do not measure cross-language retrieval or performance on an
  open-domain collection with millions of passages.

## Reproduce

Check the released numbers with just Python using `python3 check_multilingual.py`.
For a new run use Linux, Python 3.10.22 and a system Snowball library with
all seven algorithms plus English. We used Debian `libstemmer0d` 3.0.1.
In a fresh environment, from this directory run

```bash
python -m pip install numpy==2.2.6 scipy==1.15.3 pyarrow==21.0.0 torch==2.8.0 transformers==4.56.2 tokenizers==0.22.2 safetensors==0.6.2
bash run.sh "$HOME/lqe-language-run"
# Optional reproduction of the excluded source's ID counts
python audit_exclusion.py "$HOME/lqe-language-run"
```

The [driver](run.sh) verifies all downloads and builds the original Norwegian
test inputs with PyArrow. Use a fresh external work directory or reuse the
verified encoder from the English run. Preparation and prediction resume by
completed split. Keep assertions enabled and use a clean directory after a
source or environment change. The measured encoding used CPU float32,
five threads and batches of 32. Ranking uses one BLAS thread per worker.
The seven unchanged splits reused the same frozen vectors after the input
correction. The driver writes the two main tables, paired stemmer table and
audit manifest under `multilingual/runs/release/`. Only aggregate results and
hashes are included in this repository.

### Check the CLI against the saved rankings

After `run.sh`, run the following command from this directory. The optional
worker count controls how many splits are processed concurrently. One worker
uses the least memory.

```bash
python replay_cli.py "$HOME/lqe-language-run" --workers 1
```

[The replay](replay_cli.py) uses the saved query and passage vectors. It
checks both output vectors and the ordered top 15 against the archived
predictions, verifies DIFF and checks the added and removed rows. All 24,232
question pairs passed on the published run. This check exercises the ranking
path with cached embeddings. It does not re-encode the benchmark text.
