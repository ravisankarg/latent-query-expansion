"""Download only public benchmark inputs and pinned frozen checkpoint files."""
import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = {
    'raw': 'https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/',
    'encoder': ('https://huggingface.co/sentence-transformers/'
                'paraphrase-multilingual-MiniLM-L12-v2/resolve/e8f8c211226b894fcb81acc59f3b34ba3efd5f42/'),
}


def verify(path, digest):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(f'Unexpected download digest for {path}')


def fetch(root, check):
    for name, expected in json.loads((HERE / 'downloads.json').read_text()).items():
        p = root / name
        if not check and not p.exists():
            p.parent.mkdir(exist_ok=True, parents=True)
            tmp = p.with_suffix(p.suffix + '.part')
            url = SOURCES[p.parent.name] + p.name
            with urllib.request.urlopen(url, timeout=180) as stream, tmp.open('wb') as dst:
                shutil.copyfileobj(stream, dst)
            verify(tmp, expected)
            tmp.replace(p)
        verify(p, expected)
        print('verified', name, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    fetch(args.root, args.check)
