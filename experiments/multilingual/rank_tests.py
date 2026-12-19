"""Run the frozen policy on test text and vectors. Never open relevance judgments."""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from analyzer import LocalizedFocused, ROUND
from fetch_tests import HERE, SETS
from policy import realize, targets
from vector import diff, scan, top, unit


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock(folder):
    sources = ['PLAN.md', 'sources.json', 'convert_qa.py', 'fetch_tests.py', 'prepare_tests.py',
               'analyzer.py', 'rank_tests.py', 'score_tests.py', '../round-01/baseline.py']
    sources.extend('../round-05/'+p for p in ['vector.py', 'focused.py', 'terms.py', 'snapshot.py',
                                             'policy.py', 'evaluate.py'])
    record = json.dumps({p: digest(HERE/p) for p in sources}, indent=2)+'\n'
    file = folder/'policy.json'
    if not file.exists():
        file.write_text(record)
    assert file.read_text() == record, 'Source changed during test'


def run(inputs, folder, ds):
    start = time.monotonic()
    language = SETS[ds]['language']
    meta = json.loads((inputs/(ds+'.json')).read_text())
    path = inputs/'samples'/(ds+'.npz')
    assert digest(path) == meta['samples_sha256']
    with np.load(path) as f:
        X, Q, omit = f['X'], f['Q'], f['omit']
    assert np.all(omit == -1)
    docs, queries = [json.loads((inputs/'text'/f'{ds}.{k}.json').read_text()) for k in ('docs','queries')]
    models = {k: LocalizedFocused(X, docs, language, use_stemmer=(k == 'Focused'))
              for k in ['Focused', 'No stemming']}
    output = []
    for i, (q, t) in enumerate(zip(Q, queries, strict=True)):
        q0 = unit(q)
        raw = scan(X, q0, -1)
        a = top(raw)
        z = diff(q0, X[a[:5]])
        s = scan(X, z, -1)
        b = top(s)
        choices = {k: targets(b, s, raw, model.evidence.score(t, -1), -1)['Focused']
                   for k, model in models.items()}
        names, row = realize(X, {'MiniLM': (q0, a), 'DIFF': (z, b)}, s, choices, -1)
        # Confirm the reusable single-query entry point agrees with the driver.
        v, ids = models['Focused'].expand(q, t)
        assert np.array_equal(v, row['vec'][2]) and np.array_equal(ids, row['ids'][2])
        assert set(b[:5]).issubset(ids)
        output.append(row)
        if (i+1) % 1000 == 0 or i+1 == len(Q):
            print(ds, i+1, '/', len(Q), round(time.monotonic()-start, 2), 's', flush=True)
    data = {k: np.stack([row[k] for row in output]) for k in output[0]}
    lock(folder)
    temp = folder/(ds+'.partial.npz')
    np.savez(temp, names=names, **data)
    temp.replace(folder/(ds+'.npz'))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    ap = argparse.ArgumentParser()
    ap.add_argument('work', type=Path)
    ap.add_argument('--wait', action='store_true', help='Wait for each encoder output')
    args = ap.parse_args()
    root = args.work/'multilingual'
    folder = root/'runs'/'release'
    folder.mkdir(exist_ok=True, parents=True)
    lock(folder)
    for ds in SETS:
        if (folder/(ds+'.npz')).exists():
            continue
        deadline = time.monotonic() + 1800
        while args.wait and not (root/'inputs'/(ds+'.json')).is_file():
            if time.monotonic() > deadline:
                raise TimeoutError(ds)
            time.sleep(3)
        run(root/'inputs', folder, ds)
        gc.collect()
