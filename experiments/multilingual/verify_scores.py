"""Independent check of per-split published scores from pinned raw files and row indices."""
import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

from fetch_tests import SETS


def check(work):
    root = work/'multilingual'
    run = root/'runs'/'release'
    with (run/'multilingual.csv').open() as f:
        results = {(r['sample'], r['method']): r for r in csv.DictReader(f)}
    counts = defaultdict(int)
    for ds, cfg in SETS.items():
        def raw(role):
            path = root/'raw'/f'{ds}.{role}.parquet'
            assert sha256(path.read_bytes()).hexdigest() == cfg['files'][role]['sha256']
            return pq.read_table(path).to_pylist()

        def ordered(role, key):
            texts = json.loads((root/'inputs'/'text'/f'{ds}.{key}.json').read_text())
            rows = raw(role)
            assert [r['text'].strip() for r in rows] == texts
            return [str(r.get('id', r.get('_id'))) for r in rows]

        docs = ordered('corpus', 'docs')
        queries = ordered('queries', 'queries')
        relevant = defaultdict(set)
        for r in raw('qrels'):
            if r['score'] > 0:
                relevant[str(r['query-id'])].add(str(r['corpus-id']))
        assert set(queries) == set(relevant)
        num = np.array([len(relevant[q]) for q in queries])
        assert num.min() > 0
        for n in num:
            counts[int(n)] += 1
        with np.load(run/(ds+'.npz')) as f:
            names, ids = f['names'].tolist(), f['ids']
        assert ids.shape == (len(queries), 4, 15)
        retrieved = np.asarray(docs)[ids]
        hits = np.array([[len(relevant[q].intersection(ranking)) for ranking in all_methods]
                         for q, all_methods in zip(queries, retrieved, strict=True)])
        for j, name in enumerate(names):
            row = results[ds, name]
            assert abs(float(row['R15_pct']) - 100*(hits[:,j]/num).mean()) < 1.e-7
            assert abs(float(row['P15_pct']) - 100*hits[:,j].mean()/15) < 1.e-7
            diff = hits[:,j] - hits[:,names.index('DIFF')]
            assert int(row['wins']) == (diff > 0).sum()
            assert int(row['losses']) == (diff < 0).sum()
    print('Verified raw text order and scores across', sum(counts.values()), 'questions.')
    print('Question counts by number of positives:', dict(sorted(counts.items())))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    check(Path(sys.argv[1]))
