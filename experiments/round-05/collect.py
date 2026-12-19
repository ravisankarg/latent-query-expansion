"""Bundle aggregate records, audit receipts and policy hashes. Never export examples."""
import argparse
import csv
import json
from pathlib import Path

from evaluate import GROUPS, sha, stamp

HERE = Path(__file__).resolve().parent


def collect(root, destination, include_transfer):
    destination.mkdir(exist_ok=True, parents=True)
    combined = {}
    manifests = {}
    for name in ('first', 'second'):
        folder = root / 'runs' / name
        seal = json.loads((folder / 'policy.json').read_text())
        for path, expected in seal['hashes'].items():
            assert sha(HERE / path) == expected, path
        manifests[name] = dict(policy=seal, splits={})
        groups = ['main', 'stress']
        if include_transfer and name == 'first':
            groups.append('transfer')
        for group in groups:
            for ds in sum(GROUPS[group], []):
                proof = json.loads((folder / (ds + '.verified')).read_text())
                assert proof == stamp(root / 'inputs', ds, folder)
                records = json.loads((folder / (ds + '.sources')).read_text())
                for path, value in records.items():
                    if path.endswith('.output'):
                        f = folder / path.removesuffix('.output')
                    elif path.endswith('.npz'):
                        f = root / 'inputs' / 'samples' / path
                    else:
                        f = root / 'inputs' / 'text' / path
                    assert sha(f) == value
                records[ds+'.qrels'] = sha(root / 'inputs' / 'eval' / (ds + '.json'))
                records[ds+'.ids'] = sha(root / 'inputs' / 'eval' / (ds + '_ids.json'))
                manifests[name]['splits'][ds] = records
            with (folder / (group + '.csv')).open() as f:
                for row in csv.DictReader(f):
                    key = row['sample'], row['method']
                    if key in combined:
                        assert combined[key] == row, key
                    combined[key] = row
    with (destination/'results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(combined.values()))), lineterminator='\n')
        writer.writeheader()
        writer.writerows(combined.values())
    (destination/'diagnostics.csv').write_bytes((root/'runs'/'first'/'diagnostics.csv').read_bytes())
    for file in ['clustered.csv', 'shuffle.csv', 'permutation.json']:
        (destination/file).write_bytes((root/file).read_bytes())
    record = dict(runs=manifests,
                  results={file: sha(destination/file) for file in
                           ['results.csv', 'diagnostics.csv', 'clustered.csv', 'shuffle.csv', 'permutation.json']},
                  preparation={file: sha(HERE/file) for file in
                               ['snapshot.py', 'downloads.json', 'stress.py', 'diagnostics.py',
                                'clustered.py', 'permutation.py', 'score_shuffle.py',
                                'focused.py', 'replay.py']})
    (destination/'manifest.json').write_text(json.dumps(record, indent=2)+'\n')
    print('Exported', len(combined), 'aggregate rows to', destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--skip-transfer', action='store_true')
    args = parser.parse_args()
    collect(args.root, args.root/'report', not args.skip_transfer)
