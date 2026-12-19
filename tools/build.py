"""Build the self-contained Pages site and native GitHub table from the same aggregate CSV."""
import base64, csv, html, io, json, os
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
os.chdir(BASE)
REPO='ravisankarg/latent-query-expansion'
URL='https://github.com/'+REPO
PAGE='https://'+REPO.split('/')[0]+'.github.io/'+REPO.split('/')[1]+'/'
esc=html.escape
read=lambda p:Path(p).read_text(encoding='utf-8')
write=lambda p,t:Path(p).write_text(t,encoding='utf-8')
labels=['Main test','NFCorpus','SciFact','ArguAna','Stress check']
notes={'All':'<b>Four rounds.</b> Compare three reference methods with 36 experimental variants.',
       'Baseline':'<b>Reference methods.</b> MiniLM ranks once. Rocchio and DIFF use the same five initial results.',
       'Round 1':'<b>Geometry.</b> Can a small change to the query direction bring in missing positives?',
       'Round 2':'<b>Corpus structure.</b> Test candidate ranking with local graphs, geometric corrections and consensus.',
       'Round 3':'<b>Dictionary learning.</b> Do underrepresented components matter more than ordinary sparse overlap?',
       'Round 4':'<b>Synthetic training.</b> Can learning to recover a masked document help on real BEIR queries?'}
info=json.loads(read('data/intuition.json'))
raw=list(csv.DictReader(io.StringIO(read('data/BEIR_rounds_1_to_4.csv'))))
def numbers(t):return list(map(float,t))
methods=[];table=[];markdown=[];export=io.StringIO()
w=csv.writer(export)
w.writerow([*list(raw[0])[:2],'Intuition','Operation',*list(raw[0])[2:]])
for i,r in enumerate(raw):
    vals=list(r.values());group,name=vals[:2];why=info[name]
    assert len(why)==2 and all(why)
    w.writerow([group,name,*why,*vals[2:]])
    samples=[numbers(vals[2:8])]+[numbers(vals[k:k+6]) if vals[k]!='Not tested' else None for k in [17,23,29,35]]
    ci=numbers(vals[13:17]);counts=list(map(int,vals[8:12]))
    obj=dict(id=i,round=group,name=name,why=why,s=samples,counts=counts,ci=ci)
    methods.append(obj)
    recall,prec,dr,dp,loss,ml=samples[0]
    assert counts[0]+counts[1]+counts[2]==2029
    assert abs(100*counts[2]/2029-loss)<.000001
    assert (dr>0 and dp>=0 and loss<1)==(vals[-2]=='Yes')
    cells=[f'{recall:.3f}%',f'{prec:.3f}%',f'{dr:+.3f}',f'{dp:+.3f}',f'{loss:.2f}%']
    why0,why1=map(esc,why)
    values=''.join(f'<td class="num" data-label="{label}">{value}</td>' for label,value in zip(['R@15','P@15','Δ R','Δ P','Worse'],cells))
    table.append(f'<tr class="boardrow"><td class="method"><span class="round">{group}</span><strong>{esc(name)}</strong></td><td class="why"><span>{why0}</span><span>{why1}</span></td>{values}<td></td></tr>')
    g=group.replace('Round ','R')
    markdown.append(f'| {g} | **{name}** | {why0}<br>{why1} | '+' | '.join(cells)+f' | {counts[0]} / {counts[2]} |')
assert len(methods)==len(info)==len(set(m['name'] for m in methods))==39
assert [sum(m['round']==g for m in methods) for g in list(notes)[1:]]==[3,5,13,10,8]
assert all(m['name'] not in ['MiniLM','Rocchio','DIFF'] for m in methods[3:])
assert sum(m['s'][4] is not None for m in methods)==38
assert [sum(m['s'][0][2]>0 and (i<2 or m['s'][0][3]>=0) and (i<3 or m['s'][0][4]<1) for m in methods[3:]) for i in [1,2,3]]==[18,12,7]
assert not any(m['s'][0][2]>5 for m in methods[3:])
assert all(m['ci'][0]<=0 for m in methods[3:])
assert not any(all(s and s[2]>0 and s[3]>=0 and s[4]<1 for s in (m['s'][0],m['s'][4])) for m in methods[3:])
chart=[]
position=lambda x:(x+.8)/2*100
for key in ['Split covariance','Coverage minimax','Graph walk','Fisher contrast','Mask guarded']:
    m=next(row for row in methods if row['name']==key)
    x=m['s'][0][2];lo,hi=m['ci'][:2]
    assert -.8<=lo<x<hi<=1.2
    chart.append(f'<div class="plotrow" title="95% interval [{lo:+.3f}, {hi:+.3f}] points"><span>{key}</span><div class="track" aria-label="Interval from {lo:.3f} to {hi:.3f}"><div class="range" style="left:{position(lo):.3f}%;width:{(hi-lo)*50:.3f}%"></div><span class="point" style="left:{position(x):.3f}%"></span></div><b>{x:+.3f}</b></div>')
data=json.dumps(dict(methods=methods,samples=labels,notes=notes),ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
chunks={'CSS':read('site/style.css'),'JS':read('site/app.js'),'DATA':data,'ROWS':''.join(table),'CHART':''.join(chart),'CSV':'data:text/csv;charset=utf-8;base64,'+base64.b64encode(export.getvalue().encode()).decode(),'FIRSTNOTE':notes['All'],'ROOT':URL}
page=read('site/template.html')
for k,v in chunks.items():page=page.replace('@@'+k+'@@',v)
assert '@@' not in page and page.count('class="boardrow"')==39
write('docs/vector-only.html',page)
Path('docs/LQE_benchmark.csv').write_bytes(export.getvalue().encode())
intro=read('site/readme-top.md').replace('@@PAGE@@',PAGE)
write('README.md',intro+'\n'+'\n'.join(markdown)+'\n\n'+read('site/readme-bottom.md'))
print('Built 39 rows for GitHub, CSV and Pages.')

from round5 import build
build(URL)
