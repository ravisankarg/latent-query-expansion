"""Encode each complete test gallery and query file using the original checkpoint.

Relevance files are outside the preparation and prediction paths. Use question
and passage text alone, omitting title fields and metadata for every language.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer

from fetch_tests import HERE, SETS

sys.path.insert(0, str(HERE.parent/'round-05'))
from snapshot import MODEL, REVISION, WEIGHTS, encode, sha


def load(folder, ds, role):
    path = folder/'raw'/f'{ds}.{role}.parquet'
    assert role in ('queries', 'corpus')
    assert sha(path) == SETS[ds]['files'][role]['sha256']
    data = pq.read_table(path).to_pydict()
    ids = list(map(str, data.get('id', data.get('_id'))))
    texts = [s.strip() for s in data['text']]
    assert len(ids) == len(set(ids)) == len(texts) and all(texts)
    return ids, texts


def prepare(work):
    torch.set_num_threads(5)
    folder = work/'multilingual'
    dest = folder/'inputs'
    for sub in ('eval', 'samples', 'text'):
        (dest/sub).mkdir(parents=True, exist_ok=True)
    checkpoint = work/'encoder'
    assert sha(checkpoint/'model.safetensors') == WEIGHTS
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModel.from_pretrained(checkpoint, local_files_only=True).eval().requires_grad_(False)
    for ds in SETS:
        if (dest/(ds+'.json')).exists():
            continue
        did, docs = load(folder, ds, 'corpus')
        qid, queries = load(folder, ds, 'queries')
        assert not set(did).intersection(qid)
        print(ds, len(did), len(qid), flush=True)
        X, Q = (encode(t, tokenizer, model, 32) for t in (docs, queries))
        path = dest/'samples'/(ds+'.npz')
        np.savez(path, X=X, Q=Q, omit=np.full(len(qid), -1, dtype=np.int64))
        (dest/'eval'/(ds+'_ids.json')).write_text(json.dumps(dict(did=did, qid=qid)))
        for key, texts in [('docs', docs), ('queries', queries)]:
            (dest/'text'/f'{ds}.{key}.json').write_text(json.dumps(texts))
        summary = dict(model=MODEL, revision=REVISION, samples_sha256=sha(path), docs=len(did),
                       queries=len(qid), avg_query_chars=round(sum(map(len, queries))/len(qid), 2),
                       avg_doc_chars=round(sum(map(len, docs))/len(did), 2))
        (dest/(ds+'.json')).write_text(json.dumps(summary, indent=2)+'\n')
        print(ds, 'ready', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('work', type=Path)
    prepare(ap.parse_args().work)
