"""Search a UTF-8 JSON array of documents using frozen MiniLM and Focused.

Run fetch_encoder.py once before use. Read a single query from --query or a
stream of queries from standard input. Emit one JSON record per query, using
zero-based document rows. The encoder always runs locally.
"""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/'multilingual'))
sys.path.insert(0, str(HERE/'round-05'))
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_HUB_OFFLINE'] = '1'

import numpy as np

from analyzer import LANGUAGES, LocalizedFocused
from fetch import verify
from focused import Focused
from vector import diff, top, unit


def retrieve(index, query_vector, text):
    """Return expanded and reference results for the same unit query."""
    v, ids = index.expand(query_vector, text)
    X = index.X
    q = unit(query_vector)
    z = diff(q, X[top(X @ q, 5)])
    baseline = top(X @ z)
    scores = X @ v
    if not np.array_equal(ids, np.argsort(-scores, kind='stable')[:15]):
        raise RuntimeError('Full scan disagrees with the proposed ranking')
    return dict(rows=ids.tolist(), cosine=scores[ids].tolist(), diff_rows=baseline.tolist(),
                vector=v.tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('documents', type=Path, help='JSON array of at least 32 strings')
    p.add_argument('--encoder', type=Path, required=True, help='Verified MiniLM checkpoint directory')
    p.add_argument('--language', choices=('english', *LANGUAGES), required=True)
    p.add_argument('--query', help='If omitted, read one query per line from stdin')
    args = p.parse_args()
    texts = json.loads(args.documents.read_text(encoding='utf-8'))
    if not isinstance(texts, list) or len(texts) < 32 or not all(isinstance(t, str) and t.strip() for t in texts):
        p.error('Supply at least 32 nonempty document strings')
    texts = [t.strip() for t in texts]
    pins = json.loads((HERE/'round-05'/'downloads.json').read_text())
    for name, digest in pins.items():
        if name.startswith('encoder/'):
            verify(args.encoder/Path(name).name, digest)

    from snapshot import AutoModel, AutoTokenizer, encode, torch
    torch.set_num_threads(5)
    tokenizer = AutoTokenizer.from_pretrained(args.encoder, local_files_only=True)
    model = AutoModel.from_pretrained(args.encoder, local_files_only=True).eval().requires_grad_(False)
    with redirect_stdout(sys.stderr):
        X = encode(texts, tokenizer, model, 32)
    if args.language == 'english':
        index = Focused(X, texts)
    else:
        index = LocalizedFocused(X, texts, args.language)
    for line in [args.query] if args.query is not None else sys.stdin:
        text = line.strip()
        if not text:
            p.error('Query text cannot be empty')
        with redirect_stdout(sys.stderr):
            q = encode([text], tokenizer, model, 1)[0]
        print(json.dumps(retrieve(index, q, text), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
