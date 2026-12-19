"""Post-scoring checks. Rescore ordered prefixes and the older angular restriction.

This only chooses between two audited vectors for the angle sensitivity check.
It never changes or exports a query-level ranking.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate import GROUPS, stamp

KS = (1, 5, 10, 15)


def details(inputs, run, ds):
    assert stamp(inputs, ds, run) == json.loads((run / (ds + '.verified')).read_text())
    ids = json.loads((inputs / 'eval' / (ds + '_ids.json')).read_text())
    qrels = json.loads((inputs / 'eval' / (ds + '.json')).read_text())
    with np.load(run / (ds + '.npz')) as f:
        j = f['names'].tolist().index('Focused')
        ref, target = f['ids'][:, 1], f['ids'][:, j]
        angles = f['angle'][:, j]
    result = []
    for i, qid in enumerate(ids['qid']):
        rel = qrels[qid]
        denominator = sum(value > 0 for value in rel.values())
        assert denominator > 0
        assert set(ref[i, :5]).issubset(target[i])
        ranked = np.stack([ref[i], target[i], target[i] if angles[i] <= 15 else ref[i]])
        hit = np.array([[rel.get(ids['did'][d], 0) > 0 for d in row] for row in ranked])
        total = hit.cumsum(axis=1)[:, np.asarray(KS)-1]
        result.append(np.stack([100*total/denominator, 100*total/KS, total], axis=-1))
    return np.array(result)


def compute(root, groups):
    folder = root / 'runs' / 'first'
    rows = []
    for group in groups:
        with (folder / (group+'.csv')).open() as f:
            report = {(r['sample'], r['method']): r for r in csv.DictReader(f)}
        parts = GROUPS[group]
        data = {s: details(root/'inputs', folder, s) for p in parts for s in p}
        sets = {group: [np.concatenate([data[s] for s in p]) for p in parts]}
        if len(parts) > 1:
            sets.update({s: [x] for s, x in data.items()})
        for name, mats in sets.items():
            means = np.mean([m.mean(axis=0) for m in mats], axis=0)
            pooled = np.concatenate(mats)
            for i, method in enumerate(('DIFF', 'Focused', '15 degree sensitivity')):
                for j, k in enumerate(KS):
                    r, p = means[i, j, :2]
                    dr, dp = means[i, j, :2] - means[0, j, :2]
                    delta = pooled[:, i, j, 2] - pooled[:, 0, j, 2]
                    losses = int(np.sum(delta < 0))
                    if k == 15 and i < 2:
                        row = report[name, method]
                        assert abs(float(row['R15_pct']) - r) < 1.e-7
                        assert abs(float(row['P15_pct']) - p) < 1.e-7
                        assert int(row['losses']) == losses
                    rows.append(dict(sample=name, method=method, k=k, queries=len(pooled),
                                     recall=round(r, 8), precision=round(p, 8),
                                     recall_change=round(dr, 8), precision_change=round(dp, 8),
                                     losses=losses))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('groups', nargs='+', choices=GROUPS)
    args = parser.parse_args()
    rows = compute(args.root, args.groups)
    with (args.root/'runs'/'first'/'diagnostics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
