"""Reproduce the ID-integrity failure of the excluded conversion without ranking."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq

from fetch_tests import HERE, fetch


def inspect(work):
    folder = work/'multilingual'/'raw'
    folder.mkdir(parents=True, exist_ok=True)
    ds, cfg = next(iter(json.loads((HERE/'excluded.json').read_text()).items()))
    data = {}
    for role, f in cfg['files'].items():
        path = folder/f'{ds}.{role}.parquet'
        fetch((path, cfg, f))
        columns = ['id'] if role != 'qrels' else ['query-id', 'corpus-id', 'score']
        data[role] = pq.read_table(path, columns=columns).to_pylist()
    docs = {d['id'] for d in data['corpus']}
    questions = {q['id'] for q in data['queries']}
    positives = defaultdict(set)
    for r in data['qrels']:
        if r['score'] > 0:
            positives[r['query-id']].add(r['corpus-id'])
    assert questions == set(positives)
    outside = [v - docs for v in positives.values()]
    summary = dict(questions=len(questions), documents=len(docs), judgments=len(data['qrels']),
                   missing_links=sum(map(len, outside)), missing_document_ids=len(set.union(*outside)),
                   reachable_positive_counts=dict(sorted(Counter(len(v & docs) for v in positives.values()).items())))
    assert summary['missing_links'] == 490 and summary['reachable_positive_counts'][0] == 13
    print(json.dumps(summary, indent=2))
    (folder.parent/'exclusion.json').write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    inspect(Path(sys.argv[1]))
