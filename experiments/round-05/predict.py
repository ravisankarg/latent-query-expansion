"""Label-free driver. Save a common source manifest before processing any split."""
import argparse
import hashlib
import importlib
import json
import time
from pathlib import Path

import numpy as np


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def seal(folder, module):
    here = Path(__file__).resolve().parent
    files = ['../round-01/baseline.py', 'predict.py', 'policy.py', 'terms.py', 'vector.py',
             'evaluate.py', 'PLAN.md']
    if module != 'policy':
        files += [module + '.py', module + '.md']
    hashes = {name: sha(here / name) for name in files}
    record = json.dumps(dict(module=module, hashes=hashes), indent=2) + '\n'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'policy.json'
    if not path.exists():
        path.write_text(record)
    if path.read_text() != record:
        raise ValueError('Code changed. Use a new run name.')


def run(root, folder, module, sets):
    inputs = root / 'inputs'
    expander = importlib.import_module(module).Expander
    cached = None
    for ds in sets:
        start = time.perf_counter()
        dest = folder / (ds + '.npz')
        if dest.exists():
            raise ValueError('Use a fresh output directory')
        corpus = ds.split('_')[0]
        source = inputs / 'samples' / (ds + '.npz')
        doc_path = inputs / 'text' / (corpus + '.docs.json')
        q_path = inputs / 'text' / (ds + '.queries.json')
        receipt = {p.name: sha(p) for p in (source, doc_path, q_path)}
        with np.load(source) as f:
            X, Q, omit = f['X'], f['Q'], f['omit']
        texts = json.loads(q_path.read_text())
        if cached != corpus:
            index = expander(X, json.loads(doc_path.read_text()))
            cached = corpus
        else:
            assert np.array_equal(index.dense.X, X)
        print(ds, 'index', round(time.perf_counter() - start, 2), flush=True)
        out = []
        for i, (q, text, skip) in enumerate(zip(Q, texts, omit, strict=True)):
            names, result = index.expand(q, text, skip)
            out.append(result)
            if (i+1) % 200 == 0 or i+1 == len(Q):
                print(ds, i+1, '/', len(Q), round(time.perf_counter() - start, 2), 's', flush=True)
        data = {k: np.stack([row[k] for row in out]) for k in out[0]}
        seal(folder, module)
        np.savez(dest, names=names, **data)
        receipt[dest.name + '.output'] = sha(dest)
        (folder / (ds + '.sources')).write_text(json.dumps(receipt, indent=2))
        print('methods', names, '\nfallbacks', data['failed'].sum(0), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('name')
    ap.add_argument('sets', nargs='+')
    ap.add_argument('--module', default='policy')
    args = ap.parse_args()
    folder = args.root / 'runs' / args.name
    seal(folder, args.module)
    run(args.root, folder, args.module, args.sets)
