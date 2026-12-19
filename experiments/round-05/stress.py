"""Remove stress inputs that repeat a main-test query, before ranking."""
import argparse
import json
from pathlib import Path

import numpy as np


def key(t):
    return ' '.join(t.lower().split())


def filter_split(root, ds):
    text = root / 'text'
    base = ds.split('_')[0]
    main = {key(t) for t in json.loads((text / (base + '.queries.json')).read_text())}
    tp = text / (ds + '.queries.json')
    qp = root / 'eval' / (ds + '_ids.json')
    gp = root / 'eval' / (ds + '.json')
    sp = root / 'samples' / (ds + '.npz')
    queries = json.loads(tp.read_text())
    meta = json.loads(qp.read_text())
    gold = json.loads(gp.read_text())
    keep = [i for i, t in enumerate(queries) if key(t) not in main]
    print(ds, len(queries), '->', len(keep))
    if len(keep) == len(queries):
        return
    meta['qid'] = [meta['qid'][i] for i in keep]
    tp.write_text(json.dumps([queries[i] for i in keep]))
    qp.write_text(json.dumps(meta))
    gp.write_text(json.dumps({q: gold[q] for q in meta['qid']}))
    with np.load(sp) as f:
        X, Q, omit = f['X'], f['Q'][keep], f['omit'][keep]
    np.savez(sp, X=X, Q=Q, omit=omit)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    for ds in ('nfcorpus_train', 'nfcorpus_dev', 'scifact_train'):
        filter_split(args.root / 'inputs', ds)
