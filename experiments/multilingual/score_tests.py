"""Check all ranking receipts before reading the complete test judgments."""
import argparse
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq

from fetch_tests import HERE, SETS
sys.path.insert(0, str(HERE.parent/'round-05'))
from evaluate import GROUPS, score, sha, stamp


def evaluate(work):
    root = work/'multilingual'
    inputs, folder = root/'inputs', root/'runs'/'release'
    policy = json.loads((folder/'policy.json').read_text())
    for name, value in policy.items():
        assert sha(HERE/name) == value
    export = {'policy': policy, 'sets': {}}
    for ds, cfg in SETS.items():
        proof = json.loads((folder/(ds+'.verified')).read_text())
        assert stamp(inputs, ds, folder) == proof
        meta = json.loads((inputs/(ds+'.json')).read_text())
        assert proof['samples/'+ds+'.npz'] == meta['samples_sha256']
        export['sets'][ds] = dict(**meta, language=cfg['language'], task=cfg['task'], verified=proof)
    for ds, cfg in SETS.items():
        path = root/'raw'/(ds+'.qrels.parquet')
        assert sha(path) == cfg['files']['qrels']['sha256']
        meta = json.loads((inputs/'eval'/(ds+'_ids.json')).read_text())
        documents = set(meta['did'])
        gold = {}
        for r in pq.read_table(path).to_pylist():
            q, d, v = str(r['query-id']), str(r['corpus-id']), int(r['score'])
            assert d in documents and v == float(r['score'])
            existing = gold.setdefault(q, {})
            assert d not in existing or existing[d] == v
            existing[d] = v
        assert set(gold) == set(meta['qid']) and all(max(row.values()) > 0 for row in gold.values())
        (inputs/'eval'/(ds+'.json')).write_text(json.dumps(gold))
    GROUPS['multilingual'] = [[s] for s in SETS]
    score(inputs, folder, 'multilingual')
    GROUPS['mteb'] = [[s] for s in SETS if 'source' not in SETS[s]]
    score(inputs, folder, 'mteb')
    export['mteb_sha256'] = sha(folder/'mteb.csv')
    export['results_sha256'] = sha(folder/'multilingual.csv')
    (folder/'manifest.json').write_text(json.dumps(export, indent=2)+'\n')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    cli = argparse.ArgumentParser()
    cli.add_argument('work', type=Path)
    evaluate(cli.parse_args().work)
