# Experiment source and reruns

[Round 5](round-05/README.md) has a separate reproduction guide and download script. It permits query and document text, keeps the encoder frozen and exports one exact-search vector. The [multilingual study](multilingual/README.md) tests the same ranking rule with a separate stemmer for each language and an unstemmed control.

## Run Focused on your own text

[search_text.py](search_text.py) accepts one UTF-8 JSON array of at least
32 nonempty document strings. Preserve the document order. Use a single
language per run. Start in the **repository root** with Python 3.10 and
system Snowball (`libstemmer0d` on Debian or Ubuntu).

```bash
python -m pip install numpy==2.2.6 scipy==1.15.3 torch==2.8.0 transformers==4.56.2 tokenizers==0.22.2 safetensors==0.6.2
python experiments/multilingual/fetch_encoder.py "$HOME/lqe"
python experiments/search_text.py documents.json --encoder "$HOME/lqe/encoder" --language english --query "How do I protect orchids from frost?"
```

Use `english`, `arabic`, `french`, `german`, `hindi`, `norwegian`,
`spanish` or `tamil`. The download step fetches the pinned model once.
The search command verifies the files and runs locally. Omit `--query` to
submit one question per line on standard input. Documents are embedded and
indexed once per process. Progress goes to standard error. Each result on
standard output is a JSON object with the following fields.

| Field | Meaning |
|---|---|
| `rows` | Final 15 zero-based positions in the source array, in descending cosine order |
| `cosine` | Scores in the same order |
| `diff_rows` | Reference DIFF top 15 before lexical evidence |
| `vector` | Final unit vector with 384 coordinates |

The command checks the returned order by a fresh scan. An application with
an existing embedding index can call [Focused](round-05/focused.py) or
[LocalizedFocused](multilingual/analyzer.py) directly and avoid repeating
document encoding. All queries use the same encoder and decision rule. No
training data or answer labels are needed.

## Compare stemming on your own documents

Use the [setup above](#run-focused-on-your-own-text) once. Choose the language
of the gallery and query. For example, with French documents, run

```bash
python experiments/search_text.py documents.json --encoder "$HOME/lqe/encoder" --language french --compare-stemming --query "Comment protéger les orchidées du gel ?"
```

This option is available for the seven languages in the [paired study](multilingual/README.md#does-stemming-help).
English uses the original Round 5 tokenizer and has no paired benchmark here.
The two lexical indexes share one document matrix, one query embedding and
one DIFF reference. Each ranking is checked by exact search. The comparison
requires extra text-index memory and a second search. It needs no training.
For multiple queries, omit `--query` and send one question per line.

The usual output keeps its meaning. Three additional fields describe the
comparison.

| Extra field | Meaning |
|---|---|
| `without_stemming` | The control's `rows`, `cosine` and `vector` with the same Unicode tokenizer and stemming off |
| `added_by_stemming` | Rows in the stemmed top 15 only, ordered by their stemmed ranks |
| `removed_by_stemming` | Rows in the unstemmed top 15 only, ordered by their unstemmed ranks |

An empty change list means the same documents were retrieved. Their order
can still change. Judgments are needed to tell whether a change improved
recall or precision. [Compare the measured changes by language →](https://ravisankarg.github.io/latent-query-expansion/#stemming)

## Original vector-only runs

The staging instructions below apply to the original vector-only experiments.

Each round has its own ranking code, evaluation scripts, plan and input checksums. The code starts from fixed embeddings. The public source omits document text, embedding arrays, individual queries, judgments and per-query results. **An exact replay requires the original input files.** A separately encoded snapshot supports a new experiment, with potentially different rankings.

| Round | Main question | Ranking entry point | Evaluation |
|---|---|---|---|
| [01](round-01/PLAN.md) | Can a small directional correction prevent drift? | [predict.py](round-01/predict.py) | [score.py](round-01/score.py) |
| [02](round-02/PLAN.md) | Do corpus geometry and document graphs help choose replacements? | [predict.py](round-02/predict.py) | [score.py](round-02/score.py) |
| [03](round-03/PLAN.md) | Does emphasizing missing components beat ordinary sparse matching? | [expand.py](round-03/expand.py) | [score.py](round-03/score.py) |
| [04](round-04/PLAN.md) | Does learning to recover a source document transfer to user queries? | [policy.py](round-04/policy.py) | [score4.py](round-04/score4.py) |

The first three rounds use corpus vectors without supervised pairs. Round 4 added synthetic pairs generated exclusively from the corpus. The experiment scores use real relevance judgments only during evaluation. Synthetic source recovery, conditional comparisons and perfect-selection upper bounds are separate diagnostics.

## Environment

The original runs used Linux x86-64, Python 3.12, NumPy 2.3.5 and SciPy 1.17.0. Rounds 3 and 4 compile the included sparse solver with g++ supporting C++17. Allow several GiB of free memory and temporary storage. Run these commands from the repository root on a writable system. Leave Python assertions enabled.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.17.0
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
```

## Local inputs

Obtain NFCorpus, SciFact and ArguAna from [BEIR](https://github.com/beir-cellar/beir). The frozen checkpoint was [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2). For a new snapshot, prepare vectors offline with a 128-token limit, attention-mask mean pooling and unit normalization. Keep the encoder and corpus fixed across all rounds. Text is used only to prepare a new set of inputs. Check the original [DIFF paper](https://arxiv.org/abs/2610.29464) and the [NumPy implementation](round-01/baseline.py) for the reference method.

| File stem | Split | Document rows | Query rows |
|---|---|---:|---:|
| `nfcorpus` | Main test | 3,633 | 323 |
| `scifact` | Main test | 5,183 | 300 |
| `arguana` | Main test | 8,674 | 1,406 |
| `nfcorpus_dev` | Additional | 3,633 | 323 |
| `nfcorpus_train` | Additional | 3,633 | 2,586 |
| `scifact_train` | Additional | 5,183 | 807 |

Place these files beneath a local input folder. Replace `STEM` with each name above. Use the same document vectors and row order for splits sharing a corpus. Some diagnostics assume these exact split names and sizes.

| Relative file | Contents |
|---|---|
| `samples/STEM.npz` | NumPy arrays `X` and `Q` of unit float32 document and query rows, each 384 columns. Integer vector `omit` contains the equal-ID document row for each query or −1. |
| `eval/STEM_ids.json` | JSON object with arrays `did` and `qid` of string IDs aligned to X and Q. |
| `eval/STEM.json` | JSON mapping each query ID to a mapping of document IDs to numeric relevance grades. Every evaluated query has at least one grade above zero. |
| `eval/STEM_previous.csv` | Main test splits only. A header and two rows per query, each containing the query ID, method (`Cosine` or `DIFF5`) and 15 ordered document IDs. Required for original replay only. |

## Stage a run

[stage.py](stage.py) copies only the required local inputs and source to a new directory outside the repository. Run it separately for each round. An extracted original benchmark package can serve as the input folder if you have one. The default mode checks the archived SHA-256 hashes of the six vector files and preserves the previous rankings for verification. It also validates source manifests. Save the input folder separately and keep all output folders outside the repository.

```bash
INPUTS="$HOME/beir-inputs"
WORK="$HOME/latent-runs"
for ROUND in 01 02 03 04; do
  python experiments/stage.py "$ROUND" "$INPUTS" "$WORK/round-$ROUND"
done
```

**For independently prepared vectors**, use the following alternative in place of the loop above. Even identical arrays can have different file hashes after repackaging. This mode regenerates cosine and DIFF references from the local vectors, records the new input hashes in the working copies and marks each run with `NEW_SNAPSHOT.txt`. Those reference comparisons test internal consistency only. They cannot establish agreement with the original rankings.

```bash
INPUTS="$HOME/beir-inputs"
WORK="$HOME/new-latent-runs"
for ROUND in 01 02 03 04; do
  python experiments/stage.py "$ROUND" "$INPUTS" "$WORK/round-$ROUND" --new-snapshot
done
```

## Run the experiments

The following command sequences assume staging in the same shell. Each round writes `metrics.csv` in its own working directory. Follow-up tables supplement the main comparison. Run only one round at a time to bound memory use.

### Round 1 · Directional corrections

```bash
(
  set -e
  cd "$WORK/round-01"
  python predict.py
  python score.py
  python audit.py
  python probe.py
  python opportunity.py
  python challenger.py
  python check_challenger.py
)
```

The exploratory neighbor rule in `followup_metrics.csv` ran only on the three main test splits. The probe and opportunity scripts assess which swaps could have succeeded with perfect selection.

### Round 2 · Geometry and candidate selection

```bash
(
  set -e
  cd "$WORK/round-02"
  python predict.py
  python verify.py
  python score.py
  python popularity.py
  python reconstruction.py
  python evaluate_extras.py
  python vector_probe.py
  python assess_probe.py
  python attribution.py
  python smoke_test.py
)
```

The separate popularity and reconstruction checks write `extra_metrics.csv`. The vector probe tests geometric feasibility. The report generator is omitted.

### Round 3 · Sparse coding

```bash
(
  set -e
  cd "$WORK/round-03"
  python fit.py
  python check_math.py
  python predict.py
  python audit.py
  python score.py
  python neighborhood.py
  python matched.py
  python boundary.py
  python attribution.py
  python smoke_test.py
)
```

The [matched comparison](round-03/MATCH.md) examines near-tied missed positives. Treat its percentages separately from Recall@15.

### Round 4 · Synthetic supervision

```bash
(
  set -e
  cd "$WORK/round-04"
  python prepare.py
  python bank.py
  python synthetic.py
  python extract.py
  python learning.py
  python run.py
  python audit.py
  python synthetic_eval.py
  python score4.py
  python operations.py
  python diagnose.py
  python explanation.py
  python trace_results.py
  python test_prototype.py
)
```

`synthetic_metrics.csv` measures the originating document's recovery. Use `metrics.csv` for the real-query comparison.

## Interpretation and provenance

The main comparison gives each test corpus equal weight. The additional check pools the two NFCorpus partitions before weighting NFCorpus and SciFact equally. Regression rates pool queries and count any reduction in judged hits in the first 15. A stable hit count can hide a different result set. Each experiment checks membership or order by rescanning with one returned vector.

The plans and source digests record local protocol choices. All four rounds revisit familiar public benchmarks. Their intervals do not correct for selection across multiple exploratory comparisons. Published scripts match the experiment source byte for byte. The Round 1–3 charter copies omit a personal name, and the three `locked.json` files reflect the corresponding charter digest change. The original method and numerical input digests are retained.
