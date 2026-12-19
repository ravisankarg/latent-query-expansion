"""Check the single-method API against all first-arm outputs, without judgments."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from evaluate import stamp, sha
from focused import Focused
from vector import scan, top


def replay(root, datasets):
    inputs = root / 'inputs'
    folder = root / 'runs' / 'first'
    last = None
    for ds in datasets:
        corpus = ds.split('_')[0]
        assert stamp(inputs, ds, folder) == json.loads((folder / (ds+'.verified')).read_text())
        receipt = json.loads((folder / (ds+'.sources')).read_text())
        text = inputs / 'text' / (ds + '.queries.json')
        docs = inputs / 'text' / (corpus + '.docs.json')
        assert sha(text) == receipt[text.name] and sha(docs) == receipt[docs.name]
        assert sha(folder / (ds + '.npz')) == receipt[ds + '.npz.output']
        with np.load(inputs / 'samples' / (ds + '.npz')) as f:
            X, Q, omit = f['X'], f['Q'], f['omit']
        with np.load(folder / (ds + '.npz')) as f:
            j = f['names'].tolist().index('Focused')
            refs, vecs = f['ids'][:, j], f['vec'][:, j]
            baseline = f['ids'][:, 1]
        if corpus != last:
            model = Focused(X, json.loads(docs.read_text()))
            last = corpus
        queries = json.loads(text.read_text())
        start = time.perf_counter()
        for i, (q, t, skip) in enumerate(zip(Q, queries, omit, strict=True)):
            v, ids = model.expand(q, t, skip)
            assert np.array_equal(v, vecs[i]), (ds, i, 'vector')
            assert np.array_equal(ids, refs[i]), (ds, i, 'ranking')
            assert set(baseline[i, :5]).issubset(ids)
            assert np.array_equal(ids, top(scan(X, v, skip)))
        print(ds, len(Q), 'identical vectors and lists', round(time.perf_counter()-start, 2), 's', flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('datasets', nargs='+')
    args = parser.parse_args()
    replay(args.root, args.datasets)
