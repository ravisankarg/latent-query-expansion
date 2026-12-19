"""Check the published source hashes and recompute aggregate comparisons offline."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

from fetch_tests import HERE, SETS


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, fields):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    table = {tuple(r[k] for k in fields): r for r in rows}
    assert len(table) == len(rows)
    return table


def close(x, y):
    assert abs(float(x)-float(y)) < 2.e-7, (x, y)


def check(folder):
    manifest = json.loads((folder/'manifest.json').read_text())
    policy, sets = manifest['policy'], manifest['sets']
    for path, digest in policy.items():
        assert sha(HERE/path) == digest, path
    policy_hash = hashlib.sha256((json.dumps(policy, indent=2)+'\n').encode()).hexdigest()
    assert sha(folder/'multilingual.csv') == manifest['results_sha256']
    assert sets.keys() == SETS.keys() and len(sets) == 8
    assert sum(m['docs'] for m in sets.values()) == 18541
    assert sum(m['queries'] for m in sets.values()) == 24232
    assert len(set(m['language'] for m in sets.values())) == 7
    for ds, meta in sets.items():
        cfg = SETS[ds]
        assert meta['model'] == 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
        assert meta['revision'] == 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
        assert meta['language'] == cfg['language'] and meta['task'] == cfg['task']
        assert meta['avg_query_chars'] < meta['avg_doc_chars']
        proof = meta['verified']
        assert set(proof) == {f'samples/{ds}.npz', f'eval/{ds}_ids.json', f'release/{ds}.npz',
                              'release/policy.json'}
        assert proof['release/policy.json'] == policy_hash
        assert proof[f'samples/{ds}.npz'] == meta['samples_sha256']
        assert all(re.fullmatch('[0-9a-f]{64}', h) for h in proof.values())
        assert set(cfg['files']) == {'corpus', 'queries', 'qrels'}
        source = [cfg['source']] if 'source' in cfg else cfg['files'].values()
        assert all('test-' in f['path'] for f in source)

    scores = load(folder/'multilingual.csv', ['sample', 'method'])
    stems = load(folder/'stemming.csv', ['sample'])
    methods = ['MiniLM', 'DIFF', 'Focused', 'No stemming']
    assert sha(folder/'mteb.csv') == manifest['mteb_sha256']
    mteb = load(folder/'mteb.csv', ['sample', 'method'])
    assert len(scores) == 36 and len(mteb) == 32 and len(stems) == 10
    for key, row in mteb.items():
        if key[0] != 'mteb':
            assert scores[key] == row
        else:
            scores[key] = row
    groups = {'mteb': [s for s in SETS if 'source' not in SETS[s]], 'multilingual': list(SETS)}
    assert len(groups['mteb']) == 7
    for sample in [*groups, *sets]:
        members = groups.get(sample, [sample])
        count = sum(sets[s]['queries'] for s in members)
        for method in [*methods, 'paired']:
            paired = method == 'paired'
            row = stems[sample,] if paired else scores[sample, method]
            ref = scores[sample, 'No stemming' if paired else 'DIFF']
            actual = scores[sample, 'Focused'] if paired else row
            wins, ties, losses = [int(row[k]) for k in ('wins','ties','losses')]
            assert int(row['queries']) == wins+ties+losses == count
            if not paired:
                assert wins+losses <= int(row['changed']) <= count
                close(100*losses/count, row['loss_pct'])
                passed = float(row['dR_pp']) > 5 and float(row['dP_pp']) >= 0 and 100*losses < count
                assert row['goal'] == str(passed)
            for k, d, metric in [('R15_pct','dR_pp','recall'), ('P15_pct','dP_pp','precision')]:
                close(float(actual[k])-float(ref[k]), row[d])
                assert float(row[metric+'_low']) <= float(row[d]) <= float(row[metric+'_high'])
            if sample in groups:
                parts = [stems[ds,] if paired else scores[ds, method] for ds in members]
                for field in ('queries', 'wins', 'ties', 'losses'):
                    assert int(row[field]) == sum(int(x[field]) for x in parts)
                for field in ('dR_pp', 'dP_pp'):
                    close(row[field], sum(float(x[field]) for x in parts)/len(parts))
                if not paired:
                    for field in ('R15_pct', 'P15_pct'):
                        close(row[field], sum(float(x[field]) for x in parts)/len(parts))
    print('Verified 40 distinct retrieval rows, 10 paired stemmer comparisons, 8 audit records and policy hashes.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path, nargs='?', default=HERE.parents[1]/'data'/'multilingual')
    check(parser.parse_args().folder)
