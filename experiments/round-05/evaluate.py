"""Audit with no judgments, then score sealed, single-vector rankings."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

MAIN = ('nfcorpus', 'scifact', 'arguana')
EXTRA = ('nfcorpus_dev', 'nfcorpus_train', 'scifact_train')
CHECK = ('scidocs',)
GROUPS = {'main': [[s] for s in MAIN],
          'stress': [list(EXTRA[:2]), [EXTRA[2]]],
          'transfer': [[s] for s in CHECK]}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stamp(inputs, ds, folder):
    return {str(p.relative_to(p.parent.parent)): sha(p) for p in (
        inputs / 'samples' / (ds + '.npz'), inputs / 'eval' / (ds + '_ids.json'),
        folder / (ds + '.npz'), folder / 'policy.json')}


def audit(inputs, ds, folder):
    receipt = stamp(inputs, ds, folder)
    with np.load(inputs / 'samples' / (ds + '.npz')) as f:
        X, Q, omit = (f[k] for k in ('X', 'Q', 'omit'))
    with np.load(folder / (ds + '.npz')) as f:
        ids, vec, names = f['ids'], f['vec'], f['names'].tolist()
    meta = json.loads((inputs / 'eval' / (ds + '_ids.json')).read_text())
    dx = {d: i for i, d in enumerate(meta['did'])}
    n, m = len(Q), len(names)
    assert m == len(set(names)) and names[:2] == ['MiniLM', 'DIFF']
    assert len(dx) == len(meta['did']) == len(X) and len(set(meta['qid'])) == n
    assert np.array_equal(omit, [dx.get(q, -1) for q in meta['qid']])
    assert ids.shape == (n, m, 15) and vec.shape == (n, m, 384)
    assert np.issubdtype(ids.dtype, np.integer) and vec.dtype == np.float32
    for a in (X, Q, vec):
        assert np.allclose(np.linalg.norm(a, axis=-1), 1., atol=1.e-5)
    # One float32 matrix-vector multiply at a time, tie break by original row.
    count = 0
    for i, skip in enumerate(omit):
        memo = {}
        for j in range(m):
            v = vec[i, j]
            key = v.tobytes()
            if key not in memo:
                s = X @ v
                if skip >= 0:
                    s[skip] = -np.inf
                memo[key] = np.argsort(-s, kind='stable')[:15]
                count += 1
            assert np.array_equal(memo[key], ids[i, j]), (ds, i, names[j])
    assert receipt == stamp(inputs, ds, folder)
    (folder / (ds + '.verified')).write_text(json.dumps(receipt, indent=2))
    print(ds, n*m, 'verified rankings,', count, 'distinct rescans within queries', flush=True)


def read(inputs, ds, folder):
    with np.load(folder / (ds + '.npz')) as f:
        ids, names, angle, failed = f['ids'], f['names'].tolist(), f['angle'], f['failed']
    gold = json.loads((inputs / 'eval' / (ds + '.json')).read_text())
    meta = json.loads((inputs / 'eval' / (ds + '_ids.json')).read_text())
    assert set(gold) == set(meta['qid'])
    dx = {d: i for i, d in enumerate(meta['did'])}
    stats = []
    for i, q in enumerate(meta['qid']):
        pos = {d for d, grade in gold[q].items() if grade > 0}
        assert len(pos)
        good = {dx[d] for d in pos if d in dx}
        sets = [set(a) for a in ids[i]]
        base, orig = sets[1], sets[0]
        rows = []
        for j, r in enumerate(sets):
            hits = len(r & good)
            gain = (r - base) & good
            rows.append([100*hits/len(pos), 100*hits/15,
                         hits - len(base & good), hits - len(orig & good),
                         len(r - base), len(gain & orig), len(gain - orig),
                         len((base - r) & good), angle[i,j], failed[i,j]])
        stats.append(rows)
    return names, np.array(stats)


def interval(mats, j):
    """Exact empirical bootstrap distribution via multinomial sampling of paired effects."""
    rng = np.random.default_rng(5029)
    out = np.zeros((20000, 2))
    for mat in mats:
        values, counts = np.unique(mat[:, j, :2] - mat[:, 1, :2], axis=0, return_counts=True)
        n = len(mat)
        for b in range(0, len(out), 500):
            out[b:b+500] += rng.multinomial(n, counts/n, size=500) @ values / n
    return np.percentile(out / len(mats), [2.5, 97.5], axis=0).ravel()


def summary(key, mats, names):
    avg = np.mean([m.mean(axis=0)[:, :2] for m in mats], axis=0)
    pooled = np.concatenate(mats)
    for j, name in enumerate(names):
        v = pooled[:, j, :]
        n = len(v)
        wins, losses = int((v[:, 2] > 0).sum()), int((v[:, 2] < 0).sum())
        r, p = avg[j]
        dr, dp = avg[j] - avg[1]
        lr, lp, hr, hp = interval(mats, j)
        row = dict(sample=key, method=name, queries=n, R15_pct=r, P15_pct=p, dR_pp=dr, dP_pp=dp,
                   recall_low=lr, recall_high=hr, precision_low=lp, precision_high=hp,
                   wins=wins, ties=n-wins-losses, losses=losses, loss_pct=100*losses/n,
                   losses_vs_MiniLM=int((v[:, 3] < 0).sum()), changed=int((v[:, 4] > 0).sum()),
                   restored=int(v[:, 5].sum()), new_hits=int(v[:, 6].sum()), dropped=int(v[:, 7].sum()),
                   angle_max=v[:, 8].max(), over_15=int((v[:, 8] > 15).sum()),
                   fallbacks=int(v[:, 9].sum()), goal=bool(dr > 5 and dp >= 0 and losses*100 < n))
        print(f'{key:15} {name:20} {r:7.3f} {p:6.3f} {dr:+7.3f} {dp:+7.3f} {wins:4}/{losses:4}  '
              f'[{lr:+.2f}, {hr:+.2f}]  {"PASS" if row["goal"] else ""}', flush=True)
        yield {k: round(float(x), 8) if isinstance(x, (float, np.floating)) else x for k, x in row.items()}


def score(inputs, folder, group):
    groups = GROUPS[group]
    sets = sum(groups, [])
    for ds in sets:
        assert stamp(inputs, ds, folder) == json.loads((folder / (ds+'.verified')).read_text())
    data = {}
    names = None
    for ds in sets:
        order, data[ds] = read(inputs, ds, folder)
        assert names is None or names == order
        names = order
    mats = [np.concatenate([data[s] for s in part]) for part in groups]
    rows = list(summary(group, mats, names))
    if len(sets) > 1:
        for ds in sets:
            rows.extend(summary(ds, [data[ds]], names))
        if group == 'stress':
            rows.extend(summary('nf_pool', [mats[0]], names))
    with (folder / (group+'.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    cli.add_argument('run')
    cli.add_argument('action', choices=('audit', 'score'))
    cli.add_argument('items', nargs='+')
    args = cli.parse_args()
    for item in args.items:
        inputs = args.root / 'inputs'
        folder = args.root / 'runs' / args.run
        if args.action == 'audit':
            audit(inputs, item, folder)
        else:
            score(inputs, folder, item)
