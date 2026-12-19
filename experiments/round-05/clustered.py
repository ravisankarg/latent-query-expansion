"""Post-scoring sensitivity to repeated texts. No ranking or model selection."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from diagnostics import details
from evaluate import GROUPS


def cluster(data):
    # Keep copies of a normalized query together. A cluster contributes all
    # of its query rows on every draw, with the original row weighting.
    grouped = {}
    for key, effect in data:
        if key not in grouped:
            grouped[key] = np.zeros(3)
        grouped[key][:2] += effect
        grouped[key][2] += 1
    sizes, counts = np.unique(np.stack(list(grouped.values())), axis=0, return_counts=True)
    return sizes, counts


def estimate(root, group):
    rng = np.random.default_rng(5019)
    draws = np.zeros((20000, 2))
    n = distinct = 0
    for parts in GROUPS[group]:
        records = []
        for ds in parts:
            path = root / 'inputs' / 'text' / (ds + '.queries.json')
            text = json.loads(path.read_text())
            metrics = details(root/'inputs', root/'runs'/'first', ds)
            effect = metrics[:, 1, -1, :2] - metrics[:, 0, -1, :2]
            records.extend((' '.join(q.casefold().split()), delta) for q, delta in zip(text, effect, strict=True))
        n += len(records)
        sums, freq = cluster(records)
        k = freq.sum()
        distinct += k
        for i in range(0, len(draws), 500):
            block = rng.multinomial(k, freq/k, size=500) @ sums
            draws[i:i+500] += block[:, :2] / block[:, 2:]
    lo, hi = np.percentile(draws / len(GROUPS[group]), [2.5, 97.5], axis=0)
    return dict(group=group, queries=n, clusters=distinct,
                recall_low=round(lo[0], 8), recall_high=round(hi[0], 8),
                precision_low=round(lo[1], 8), precision_high=round(hi[1], 8))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('samples', nargs='+', choices=GROUPS)
    args = parser.parse_args()
    rows = [estimate(args.root, key) for key in args.samples]
    with (args.root/'clustered.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
