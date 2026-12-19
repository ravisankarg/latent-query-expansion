"""Prepare a new snapshot from BEIR archives and a pinned, frozen encoder."""
import argparse
import csv
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
REVISION = 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
WEIGHTS = 'eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def encode(texts, tokenizer, model, batch):
    start = time.monotonic()
    out = np.empty((len(texts), 384), np.float32)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for i in range(0, len(order), batch):
        rows = order[i:i + batch]
        t = tokenizer([texts[r] for r in rows], padding=True, truncation=True,
                      max_length=128, return_tensors='pt').to(model.device)
        m = t.attention_mask.unsqueeze(2)
        h = model(**t).last_hidden_state
        y = (h * m).sum(1) / m.sum(1)
        out[rows] = torch.nn.functional.normalize(y, dim=1).cpu().numpy()
        if i % (batch * 25) == 0 or i + batch >= len(order):
            print('encoded', i + len(rows), '/', len(texts), round(time.monotonic() - start, 2), 's', flush=True)
    assert np.allclose(np.linalg.norm(out, axis=1), 1, atol=1.e-5)
    return out


def load_text(archive, path):
    with archive.open(path) as f:
        data = [json.loads(line) for line in f]
    rows = {str(d['_id']): ((d.get('title') or '') + ' ' + d['text']).strip() for d in data}
    assert len(rows) == len(data)
    return rows


def prepare(root, name, encoder):
    dest = root / 'inputs'
    for sub in ('samples', 'text', 'eval', 'corpus'):
        (dest / sub).mkdir(parents=True, exist_ok=True)
    raw = root / 'raw' / (name + '.zip')
    with zipfile.ZipFile(raw) as archive:
        docs = load_text(archive, name + '/corpus.jsonl')
        queries = load_text(archive, name + '/queries.jsonl')
        did = list(docs)
        index = {key: i for i, key in enumerate(did)}
        print(name, len(did), 'documents', flush=True)
        X = encode(list(docs.values()), *encoder)
        np.save(dest / 'corpus' / (name + '.npy'), X)
        (dest / 'text' / (name + '.docs.json')).write_text(json.dumps(list(docs.values())))
        manifest = {'encoder': MODEL, 'revision': REVISION, 'zip_sha256': sha(raw),
                    'docs': len(docs), 'splits': {}}
        for split in ('test', 'dev', 'train'):
            path = name + '/qrels/' + split + '.tsv'
            if path not in archive.namelist():
                continue
            ds = name if split == 'test' else name + '_' + split
            # Only the evaluation process uses judgments. Here split membership
            # determines which query inputs to export, in the original file order.
            gold = {}
            with archive.open(path) as tsv:
                it = csv.reader(io.TextIOWrapper(tsv), delimiter='\t')
                next(it)
                for q, d, v in it:
                    gold.setdefault(q, {})[d] = int(v)
            qid = [q for q in queries if q in gold]
            assert set(qid) == set(gold)
            texts = [queries[q] for q in qid]
            Q = encode(texts, *encoder)
            omitted = np.array([index.get(q, -1) for q in qid])
            p = dest / 'samples' / (ds + '.npz')
            np.savez(p, X=X, Q=Q, omit=omitted)
            (dest / 'text' / (ds + '.queries.json')).write_text(json.dumps(texts))
            (dest / 'eval' / (ds + '_ids.json')).write_text(json.dumps(dict(did=did, qid=qid)))
            (dest / 'eval' / (ds + '.json')).write_text(json.dumps(gold))
            manifest['splits'][ds] = dict(queries=len(qid), self_rows=int((omitted >= 0).sum()),
                                           samples_sha256=sha(p))
    print(manifest, flush=True)
    (dest / (name + '.json')).write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('sets', nargs='+')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    folder = args.root / 'encoder'
    assert sha(folder / 'model.safetensors') == WEIGHTS
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True).eval().requires_grad_(False).to(args.device)
    for name in args.sets:
        prepare(args.root, name, (tok, model, args.batch))
