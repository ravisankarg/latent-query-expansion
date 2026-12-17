"""Stage one experiment outside the source tree. No inference input is downloaded."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent
TEST = ("nfcorpus", "scifact", "arguana")
SETS = TEST + ("nfcorpus_dev", "nfcorpus_train", "scifact_train")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checks(path):
    for line in path.read_text().splitlines():
        value, name = line.split()
        yield name, value


def manifests(folder):
    for path in sorted(folder.glob("*.sha256")):
        yield from checks(path)
    lock = folder / "locked.json"
    if lock.exists():
        yield from json.loads(lock.read_text()).items()


def verify(folder, inputs):
    for name, value in manifests(folder):
        data = name.startswith("samples/")
        if data and not inputs:
            continue
        if digest(folder / name) != value:
            raise ValueError(f"Digest mismatch for {folder.name}/{name}")


def new_snapshot(folder):
    """Update only input digests and dependent manifests in the new local copy."""
    for name in ("fit.sha256", "inputs.sha256", "generation.sha256", "frozen.sha256"):
        path = folder / name
        if path.exists():
            path.write_text("".join(f"{digest(folder / k)}  {k}\n" for k, _ in checks(path)))
    lock = folder / "locked.json"
    if lock.exists():
        values = {k: digest(folder / k) for k in json.loads(lock.read_text())}
        lock.write_text(json.dumps(values, indent=2))
    (folder / "NEW_SNAPSHOT.txt").write_text(
        "Local input hashes and baseline references. This is a separate replication.\n"
    )


def references(folder, dataset):
    """Capture same-snapshot baseline lists for downstream consistency checks."""
    from baseline import diff, top, unit
    paths = folder / "eval"
    meta = json.loads((paths / f"{dataset}_ids.json").read_text())
    with np.load(folder / "samples" / f"{dataset}.npz", allow_pickle=False) as data:
        X, Q, skip = (data[k] for k in ("X", "Q", "omit"))
    docs = meta["did"]
    with (paths / f"{dataset}_previous.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["query_id", "method"] + [f"rank_{i}" for i in range(1, 16)])
        for item, vec, omitted in zip(meta["qid"], Q, skip, strict=True):
            q = unit(vec)
            s = np.clip(X @ q, -1, 1)
            if omitted >= 0:
                s[omitted] = -np.inf
            first = top(s)
            z = diff(q, X[first[:5]])
            second = X @ z
            if omitted >= 0:
                second[omitted] = -np.inf
            for name, hits in (("Cosine", first), ("DIFF5", top(second))):
                writer.writerow([item, name, *(docs[j] for j in hits)])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("round", choices=("01", "02", "03", "04"))
    cli.add_argument("inputs", type=Path, help="Folder containing samples and eval")
    cli.add_argument("output", type=Path, help="Fresh directory outside the repository")
    cli.add_argument("--new-snapshot", action="store_true",
                     help="Generate baseline references and new hashes in the copy")
    args = cli.parse_args()
    origin = ROOT / ("round-" + args.round)
    destination = args.output.resolve()
    if destination.is_relative_to(ROOT.parent) or destination.exists():
        cli.error("Use a new folder outside the repository")
    verify(origin, False)
    if not args.new_snapshot:
        for k, v in manifests(origin):
            if k.startswith("samples/") and digest(args.inputs / k) != v:
                cli.error(f"Input differs at {k}. Use --new-snapshot for an independent run.")
    destination.mkdir(parents=True)
    for path in origin.iterdir():
        if path.is_file() and path.suffix in (".cpp", ".md", ".py", ".sha256", ".json"):
            shutil.copyfile(path, destination / path.name)
    for name in ("samples", "eval"):
        (destination / name).mkdir()
    for ds in SETS:
        for k in (f"samples/{ds}.npz", f"eval/{ds}_ids.json", f"eval/{ds}.json"):
            shutil.copyfile(args.inputs / k, destination / k)
    if args.new_snapshot:
        sys.path.insert(0, str(origin))
        for ds in TEST:
            references(destination, ds)
        new_snapshot(destination)
    else:
        for ds in TEST:
            k = f"eval/{ds}_previous.csv"
            shutil.copyfile(args.inputs / k, destination / k)
    verify(destination, True)
    print("Staged", destination, "with", "new" if args.new_snapshot else "original", "input hashes")


if __name__ == "__main__":
    main()
