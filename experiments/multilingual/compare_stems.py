"""Paired Focused-with-stemming minus Focused-without-stemming analysis.

Reuses the audited predictions and the original evaluation's bootstrap.
The input text, Unicode tokenizer, search thresholds, embeddings and
parameter choices are identical within each pair.
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from fetch_tests import HERE, SETS
sys.path.insert(0, str(HERE.parent/'round-05'))
from evaluate import interval, read, sha, stamp


def compare(work):
    root = work/'multilingual'
    inputs, folder = root/'inputs', root/'runs'/'release'
    meta = json.loads((folder/'manifest.json').read_text())
    assert meta['results_sha256'] == sha(folder/'multilingual.csv')
    mats = {}
    for ds in SETS:
        assert stamp(inputs, ds, folder) == meta['sets'][ds]['verified']
        names, mat = read(inputs, ds, folder)
        mats[ds] = mat[:, [names.index('Focused'), names.index('No stemming')], :2]

    rows = []
    groups = {'mteb': [s for s in SETS if 'source' not in SETS[s]], 'multilingual': list(SETS)}
    for key in [*groups, *SETS]:
        parts = [mats[s] for s in groups.get(key, [key])]
        deltas = [a[:, 0] - a[:, 1] for a in parts]
        dr, dp = np.mean([delta.mean(axis=0) for delta in deltas], axis=0)
        lr, lp, hr, hp = interval(parts, 0)
        effects = np.concatenate(deltas)[:, 0]
        wins, losses = int((effects > 0).sum()), int((effects < 0).sum())
        rows.append(dict(sample=key, queries=len(effects), dR_pp=round(float(dr), 8),
                         dP_pp=round(float(dp), 8), recall_low=round(float(lr), 8),
                         recall_high=round(float(hr), 8), precision_low=round(float(lp), 8),
                         precision_high=round(float(hp), 8), wins=wins,
                         ties=len(effects)-wins-losses, losses=losses))
        print(f'{key:20} {dr:+.3f} [{lr:+.3f}, {hr:+.3f}] {dp:+.3f} {wins}/{losses}')
    with (folder/'stemming.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    compare(Path(sys.argv[1]))
