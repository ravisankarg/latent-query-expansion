"""Re-evaluate DIFF and Focused after changing corpus order. No ranker imports."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate import GROUPS, read, stamp


def compute(root, groups):
    source = root / 'shuffled'
    folder = source / 'results'
    datasets = [ds for k in groups for part in GROUPS[k] for ds in part]
    for ds in datasets:
        assert stamp(source, ds, folder) == json.loads((folder / (ds + '.verified')).read_text())
    changes = json.loads((root/'permutation.json').read_text())
    for ds in datasets:
        gold = ds + '.json'
        (source/'eval'/gold).write_bytes((root/'inputs'/'eval'/gold).read_bytes())
    data = {ds: read(source, ds, folder)[1] for ds in datasets}
    for group in groups:
        mats = [np.concatenate([data[ds] for ds in part]) for part in GROUPS[group]]
        scores = np.mean([m.mean(axis=0) for m in mats], axis=0)
        delta = np.concatenate(mats)[:, 2, 2]
        entries = [changes[ds] for part in GROUPS[group] for ds in part]
        yield dict(group=group, queries=len(delta), order_changed=sum(x['order_changed'] for x in entries),
                   membership_changed=sum(x['membership_changed'] for x in entries),
                   vector_multiset_changed=sum(x['vector_multiset_changed'] for x in entries),
                   diff_R=round(scores[1,0], 8), diff_P=round(scores[1,1], 8),
                   focused_R=round(scores[2,0], 8), focused_P=round(scores[2,1], 8),
                   dR_pp=round(scores[2,0]-scores[1,0], 8), dP_pp=round(scores[2,1]-scores[1,1], 8),
                   wins=int((delta>0).sum()), losses=int((delta<0).sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('samples', nargs='+', choices=GROUPS)
    args = parser.parse_args()
    rows = list(compute(args.root, args.samples))
    with (args.root/'shuffle.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
