"""Independently validate predictions, export ordered rankings, and record receipts.

Run from the experiment root after predict.py. This audit uses only NumPy
and the standard library. It never reads relevance judgments.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

TEST = ("nfcorpus", "scifact", "arguana")
SETS = TEST + ("nfcorpus_dev", "scifact_train", "nfcorpus_train")


def require(ok, *details):
    if not ok:
        raise ValueError(*details)


def top15(score):
    """Exact stable top 15. Resolve any boundary ties by corpus row number."""
    floor = np.partition(score, -15)[-15]
    better = np.flatnonzero(score > floor)
    tied = np.flatnonzero(score == floor)
    selected = np.concatenate((better, tied[:15 - len(better)]))
    return selected[np.argsort(-score[selected], kind="stable")]


def verify(ds, digest):
    path = Path("results") / (ds + ".npz")
    with path.open("rb") as raw:
        actual = hashlib.file_digest(raw, "sha256").hexdigest()
        require(actual == digest, ds, "prediction SHA256 mismatch")
        raw.seek(0)
        with np.load(raw, allow_pickle=False) as f:
            methods, vec, rows = f["methods"].tolist(), f["vec"], f["ids"]
    with np.load(Path("samples") / (ds + ".npz"), allow_pickle=False) as f:
        X, Q, omit = f["X"], f["Q"], f["omit"]
    ids = json.loads((Path("eval") / (ds + "_ids.json")).read_text())
    qid, did = ids["qid"], ids["did"]
    n, m = len(qid), len(methods)
    require(methods[:3] == ["MiniLM", "Rocchio", "DIFF"] and len(set(methods)) == m,
            ds, "unexpected or duplicate method names", methods)
    require(n == len(set(qid)) and len(set(did)) == len(did), ds, "duplicate identifiers")
    require(X.shape == (len(did), 384) and Q.shape == (n, 384), ds, "sample dimensions")
    require(vec.shape == (n, m, 384) and rows.shape == (n, m, 15), ds, "result dimensions")
    require(np.issubdtype(rows.dtype, np.integer), ds, "non-integer row numbers")
    require(np.allclose(np.linalg.norm(X, axis=1), 1., atol=1e-5), ds, "corpus norms")
    require(np.allclose(np.linalg.norm(vec, axis=2), 1., atol=1e-5), ds, "query norms")
    ix = {d: i for i, d in enumerate(did)}
    excluded = [ix.get(q, -1) for q in qid]
    require(np.array_equal(excluded, omit), ds, "self-exclusion mask mismatch")
    ref = {}
    if ds in TEST:
        with (Path("eval") / (ds + "_previous.csv")).open(newline="") as f:
            reader = csv.reader(f)
            next(reader)
            for q, method, *ranking in reader:
                ref[q, method] = ranking

    compared = 0
    for i, (q, skip) in enumerate(zip(qid, excluded)):
        for j, method in enumerate(methods):
            score = X @ vec[i, j]
            if skip >= 0:
                score[skip] = -np.inf
            found = top15(score)
            require(np.array_equal(found, rows[i, j]), ds, q, method,
                    "ordered retrieval mismatch", found, rows[i, j])
            if ds in TEST and j in (0, 2):
                prior = "Cosine" if j == 0 else "DIFF5"
                require([did[x] for x in found] == ref[q, prior],
                        ds, q, method, "prior baseline mismatch")
                compared += 1
    summary = dict(dataset=ds, queries=n, methods=m, full_scans=n*m,
                   rankings_matched_prior=compared, self_exclusions=sum(i>=0 for i in excluded))
    print(summary, flush=True)
    return summary, methods, qid, rows


def main():
    pred = json.loads(Path("predictions.json").read_text())
    require(set(pred) == set(SETS), "unexpected set of prediction files", sorted(pred))
    summaries = []
    expected = None
    with ProcessPoolExecutor(max_workers=3) as ex:
        for summary, methods, qid, rows in ex.map(verify, SETS, [pred[d] for d in SETS]):
            if expected is None:
                expected = methods
            require(expected == methods, summary["dataset"], "method order mismatch")
            summaries.append((summary, qid, rows))
    with Path("rankings.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["set", "qid", "method"] + [f"row_{k+1}" for k in range(15)])
        for summary, qid, rows in summaries:
            for q, rankings in zip(qid, rows):
                for method, row in zip(expected, rankings):
                    writer.writerow([summary["dataset"], q, method, *row.tolist()])
    report = dict(checked=pred, audit=[s[0] for s in summaries])
    Path("verification.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
