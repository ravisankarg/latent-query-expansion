"""Label-free stability check. Shuffle the documents and restore row identities."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import audit, sha, stamp
from vector import angle, scan, top, diff, unit
from focused import Focused


def verify(root, datasets):
    inputs = root / 'inputs'
    run = root / 'runs' / 'first'
    shuffled = root / 'shuffled'
    for d in ('samples', 'eval', 'results'):
        (shuffled/d).mkdir(exist_ok=True, parents=True)
    folder = shuffled/'results'
    manifest = {p: sha(Path(__file__).parent/p) for p in
                ['permutation.py','focused.py','vector.py','terms.py','../round-01/baseline.py']}
    (folder/'policy.json').write_text(json.dumps(manifest))
    last = None
    results = {}
    for ds in datasets:
        assert stamp(inputs, ds, run) == json.loads((run / (ds + '.verified')).read_text())
        corpus = ds.split('_')[0]
        with np.load(inputs / 'samples' / (ds + '.npz')) as f:
            X, Q, omit = f['X'], f['Q'], f['omit']
        with np.load(run / (ds + '.npz')) as f:
            j = f['names'].tolist().index('Focused')
            refs = f['ids'][:, j]
        if corpus != last:
            docs = json.loads((inputs / 'text' / (corpus+'.docs.json')).read_text())
            perm = np.random.default_rng(1912).permutation(len(X))
            inverse = np.argsort(perm)
            model = Focused(X[perm], [docs[i] for i in perm])
            last = corpus
        queries = json.loads((inputs / 'text' / (ds+'.queries.json')).read_text())
        meta = json.loads((inputs/'eval'/(ds+'_ids.json')).read_text())
        meta['did'] = [meta['did'][i] for i in perm]
        (shuffled/'eval'/(ds+'_ids.json')).write_text(json.dumps(meta))
        np.savez(shuffled/'samples'/(ds+'.npz'), X=model.X, Q=Q,
                 omit=np.where(omit < 0, -1, inverse[omit]))
        vecs, orders, angles = [], [], []
        changes = order_changes = distinct = 0
        for q, text, skip, ref in zip(Q, queries, omit, refs, strict=True):
            exclude = inverse[skip] if skip >= 0 else -1
            v, ids = model.expand(q, text, exclude)
            initial = unit(q)
            a = top(scan(model.X, initial, exclude))
            z = diff(initial, model.X[a[:5]])
            b = top(scan(model.X, z, exclude))
            vecs.append([initial, z, v])
            orders.append([a, b, ids])
            angles.append([angle(initial,z), 0., angle(v,z)])
            restored = perm[ids]
            assert skip not in restored
            order_changes += int(not np.array_equal(restored, ref))
            if set(restored) != set(ref):
                changes += 1
                distinct += int(sorted(X[i].tobytes() for i in restored)
                                != sorted(X[i].tobytes() for i in ref))
        np.savez(folder/(ds+'.npz'), ids=orders, vec=vecs, angle=angles,
                 failed=np.zeros((len(Q), 3), bool), names=['MiniLM', 'DIFF', 'Focused'])
        audit(shuffled, ds, folder)
        results[ds] = dict(queries=len(Q), order_changed=order_changes,
                           membership_changed=changes, vector_multiset_changed=distinct)
        print(ds, results[ds], flush=True)
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    cli.add_argument('sets', nargs='+')
    args = cli.parse_args()
    result = verify(args.root, args.sets)
    (args.root / 'permutation.json').write_text(json.dumps(result, indent=2)+'\n')
