"""Validate the Round 5 aggregate release with the standard library alone."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def check(folder, transfer=True):
    manifest = json.loads((folder/'manifest.json').read_text())
    for base, entries in [(folder, manifest['results']), (HERE, manifest['preparation'])]:
        for path, expected in entries.items():
            assert digest(base/path) == expected, path
    for run in manifest['runs'].values():
        for path, expected in run['policy']['hashes'].items():
            assert digest(HERE/path) == expected, path
    first, second = [manifest['runs'][name]['splits'] for name in ('first', 'second')]
    for ds, records in second.items():
        assert all(first[ds][key] == val for key, val in records.items() if not key.endswith('.output'))
    data = read(folder/'results.csv')
    scores = {(r['sample'], r['method']): r for r in data}
    assert len(scores) == len(data) == 17*9 + 11*int(transfer)
    for (sample, method), row in scores.items():
        ref = scores[sample, 'DIFF']
        n, wins, ties, losses = (int(row[k]) for k in ['queries', 'wins', 'ties', 'losses'])
        assert n == wins+ties+losses and wins+losses <= int(row['changed']) <= n
        assert abs(100*losses/n - float(row['loss_pct'])) < 1.e-7
        for metric, delta in [('R15_pct', 'dR_pp'), ('P15_pct', 'dP_pp')]:
            assert abs(float(row[metric])-float(ref[metric])-float(row[delta])) < 2.e-7
        passed = float(row['dR_pp']) > 5 and float(row['dP_pp']) >= 0 and 100*losses < n
        assert row['goal'] == str(passed)
    for group, parts in [('main', ['nfcorpus', 'scifact', 'arguana']), ('stress', ['nf_pool', 'scifact_train'])]:
        for (sample, method), row in scores.items():
            if sample != group:
                continue
            for col in ['R15_pct', 'P15_pct', 'dR_pp', 'dP_pp']:
                mean = sum(float(scores[p, method][col]) for p in parts)/len(parts)
                assert abs(mean-float(row[col])) < 1.e-7
            for col in ['wins', 'losses', 'queries', 'losses_vs_MiniLM', 'changed', 'fallbacks']:
                assert int(row[col]) == sum(int(scores[p, method][col]) for p in parts)
    # The reference was reconstructed independently. Compare to published numbers.
    originals = read(REPO/'data'/'BEIR_rounds_1_to_4.csv')[:3]
    for original in originals:
        method = original['Method or variant']
        for group, prefix in [('main', ''), ('stress', 'Stress check '), ('nfcorpus', 'NFCorpus '),
                              ('arguana', 'ArguAna '), ('scifact', 'SciFact ')]:
            for col, metric in [('R15_pct', 'R'), ('P15_pct', 'P')]:
                field = (('Recall' if metric == 'R' else 'Precision') if not prefix else prefix+metric)+'@15 (%)'
                assert abs(float(scores[group, method][col])-float(original[field])) < 1.e-6, (method, field)
    for r in read(folder/'diagnostics.csv'):
        if r['k'] == '15' and r['method'] in ('Focused', 'DIFF'):
            ref = scores[r['sample'], r['method']]
            for col, other in [('recall', 'R15_pct'), ('precision', 'P15_pct'), ('losses', 'losses')]:
                assert abs(float(r[col])-float(ref[other])) < 1.e-7
    print('Checked', len(data), 'result rows, source hashes, reconstructed baselines and both macro calculations.')
    print('Main passes', [name for (ds, name), row in scores.items() if ds == 'main' and row['goal'] == 'True'])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', nargs='?', type=Path, default=REPO/'data'/'round-05')
    parser.add_argument('--skip-transfer', action='store_true')
    args = parser.parse_args()
    check(args.folder, not args.skip_transfer)
