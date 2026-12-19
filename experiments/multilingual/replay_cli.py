"""Verify both CLI rankings against every archived prediction in a local run.

Uses only the cached texts, frozen vectors and audit records. Run after run.sh.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

from fetch_tests import HERE, SETS
sys.path.insert(0, str(HERE.parent))
from search_text import LocalizedFocused, retrieve
import numpy as np


def check_split(task):
    root, ds = task
    inputs, folder = root/'inputs', root/'runs'/'release'
    meta = json.loads((folder/'manifest.json').read_text())['sets'][ds]
    sample, saved = inputs/'samples'/(ds+'.npz'), folder/(ds+'.npz')
    for path in (sample, saved):
        key = path.parent.name + '/' + path.name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == meta['verified'][key]
    with np.load(sample) as f:
        X, Q = f['X'], f['Q']
    with np.load(saved) as f:
        names, ids, vec = f['names'].tolist(), f['ids'], f['vec']
    docs, queries = [json.loads((inputs/'text'/f'{ds}.{kind}.json').read_text())
                     for kind in ('docs', 'queries')]
    index = LocalizedFocused(X, docs, meta['language'])
    control = LocalizedFocused(index.X, docs, meta['language'], use_stemmer=False)
    assert len(queries) == len(Q) == len(ids) == meta['queries']
    for i, (q, text) in enumerate(zip(Q, queries, strict=True)):
        out = retrieve(index, q, text, control=control)
        assert out['diff_rows'] == ids[i, names.index('DIFF')].tolist()
        for method, part in [('Focused', out), ('No stemming', out['without_stemming'])]:
            j = names.index(method)
            assert part['rows'] == ids[i, j].tolist(), (ds, i, method)
            assert np.array_equal(part['vector'], vec[i, j]), (ds, i, method)
        a, b = set(out['rows']), set(out['without_stemming']['rows'])
        assert set(out['added_by_stemming']) == a - b
        assert set(out['removed_by_stemming']) == b - a
    print(ds, len(Q), 'paired queries verified', flush=True)
    return len(Q)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        total = sum(pool.map(check_split, [(args.work/'multilingual', ds) for ds in SETS]))
    print('Verified both CLI vectors and rankings for', total, 'queries.')
