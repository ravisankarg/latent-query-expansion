"""Download or check the six pinned encoder files without fetching BEIR."""
import json
from pathlib import Path
import shutil
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'round-05'))
from fetch import HERE, SOURCES, verify


def fetch_encoder(root):
    for name, expected in json.loads((HERE/'downloads.json').read_text()).items():
        if not name.startswith('encoder/'):
            continue
        path = root/name
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(path.suffix+'.part')
            with urllib.request.urlopen(SOURCES['encoder'] + path.name, timeout=300) as src, temp.open('wb') as out:
                shutil.copyfileobj(src, out)
            verify(temp, expected)
            temp.replace(path)
        verify(path, expected)
        print('verified', name, flush=True)


if __name__ == '__main__':
    fetch_encoder(Path(sys.argv[1]))
