"""Check the summary against the raw aggregate tables. No embeddings required."""
import csv, re, io, json, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
data=ROOT/'data'
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
rows=read(ROOT/'docs/LQE_benchmark.csv')
byid={r['Method or variant']:r for r in rows}
seen=set()
samples={'Test macro':'','nfcorpus':'NFCorpus ','arguana':'ArguAna ','scifact':'SciFact ','Stress macro':'Stress check '}
for f in sorted(data.glob('round-*/*metrics.csv')):
    if 'synthetic' in f.name:continue
    for a in read(f):
        if a['sample'] not in samples:continue
        m=a.get('method','Neighbor distinctiveness')
        b=byid[m];prefix=samples[a['sample']];main=prefix==''
        seen.add((m,prefix))
        for old,new in [('R15_pct','Recall@15 (%)' if main else 'R@15 (%)'),('P15_pct','Precision@15 (%)' if main else 'P@15 (%)'),('loss_pct','Worse vs DIFF (%)'),('dR_pp','Recall change vs DIFF (pp)' if main else 'Recall change (pp)'),('dP_pp','Precision change vs DIFF (pp)' if main else 'Precision change (pp)')]:
            assert abs(float(a[old])-float(b[prefix+new]))<.000001,(f,m,old)
        if main:
            for k,t in [('wins','Wins vs DIFF'),('ties','Ties vs DIFF'),('losses','Losses vs DIFF'),('changed','Top 15 sets changed vs DIFF')]:assert int(a[k])==int(b[t]),(f,m,k)
assert len(seen)==39*5-1
for md in ROOT.rglob('*.md'):
    if 'site' in md.parts:continue
    for link in re.findall(r'\[[^\]]+\]\(([^)]+)\)',md.read_text()):
        if link.startswith(('https://','http://','#')):continue
        assert (md.parent/link.split('#')[0]).exists(),(md,link)
for series in range(1,5):
    p=ROOT/'experiments'/f'round-{series:02d}'
    for h in p.glob('*.sha256'):
        for line in h.read_text().splitlines():
            digest,s=line.split()
            if not s.startswith('samples/'):assert hashlib.sha256((p/s).read_bytes()).hexdigest()==digest,(p,s)
    if (p/'locked.json').exists():
        for s,digest in json.loads((p/'locked.json').read_text()).items():
            if not s.startswith('samples/'):assert hashlib.sha256((p/s).read_bytes()).hexdigest()==digest,(p,s)
print('Validated all 194 measured method/sample rows, main test counts, relative Markdown links and public code hashes.')

# The later releases have separate hash manifests and embedded reference tables.
import subprocess, sys
for path in ('round-05/check_results.py','multilingual/check_multilingual.py'):
    subprocess.run([sys.executable, str(ROOT/'experiments'/path)], check=True)
for csvname, source in [('LQE_round_5','round-05/results'), ('LQE_multilingual','multilingual/multilingual'),
                        ('LQE_stemming','multilingual/stemming')]:
    assert (ROOT/'docs'/(csvname+'.csv')).read_bytes() == (data/(source+'.csv')).read_bytes()
