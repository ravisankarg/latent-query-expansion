"""Fetch pinned, complete MTEB test files, never train or validation."""
import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETS = json.loads((HERE/'sources.json').read_text())


def fetch(entry):
    dest, cfg, f = entry
    url = f"https://huggingface.co/datasets/mteb/{cfg['task']}/resolve/{cfg['revision']}/{f['path']}"
    for attempt in range(4):
        try:
            if dest.exists():
                content = dest.read_bytes()
            else:
                with urllib.request.urlopen(url, timeout=100) as stream:
                    content = stream.read()
            if len(content) != f['size'] or hashlib.sha256(content).hexdigest() != f['sha256']:
                raise ValueError(f'Digest mismatch for {dest.name}')
            if not dest.exists():
                dest.write_bytes(content)
            print(dest.name, len(content), flush=True)
            return
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


if __name__ == '__main__':
    path = Path(sys.argv[1]) / 'multilingual' / 'raw'
    path.mkdir(exist_ok=True, parents=True)
    jobs = [(path/f'{ds}.{role}.parquet', cfg, f) for ds, cfg in SETS.items()
            for role, f in cfg['files'].items()]
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, jobs))
