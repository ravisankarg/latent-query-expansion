"""Separate positive hits already found by MiniLM from new discoveries."""
from score import SETS,GROUPS,METHODS,csvout
from pathlib import Path
import numpy as np,json
def read(ds):
    with np.load('results/'+ds+'.npz') as f:ids=f['ids']
    meta=json.loads(Path('eval/'+ds+'_ids.json').read_text())
    gold=json.loads(Path('eval/'+ds+'.json').read_text())
    rows=[]
    for q,L in zip(meta['qid'],ids):
        pos={d for d,v in gold[q].items() if v>0}
        pur=[{meta['did'][k] for k in row}&pos for row in L]
        M,B=pur[0],pur[2];out=[]
        for v in pur:
            counts=[len((v-B)&M),len(v-(B|M)),len((B-v)&M),len((B-v)-M)]
            out.append([*counts,*[s*100/len(pos) for s in counts]])
        rows.append(out)
    return np.asarray(rows)
if __name__=='__main__':
    data={d:read(d) for d in SETS}
    table=[]
    for name,groups in GROUPS.items():
        mats=[np.concatenate([data[d] for d in g]) for g in groups]
        cnt=np.concatenate(mats)[:,:,:4].sum(0).astype(int)
        avg=np.mean([u[:,:,4:].mean(0) for u in mats],axis=0)
        for m,c,a in zip(METHODS,cnt,avg):
            table.append(dict(sample=name,method=m,restored_MiniLM_hits=c[0],new_to_both_hits=c[1],
                    lost_common_hits=c[2],lost_DIFF_only_hits=c[3],restored_pp=a[0],new_pp=a[1],
                    lost_common_pp=a[2],lost_DIFF_only_pp=a[3],net_pp=a[0]+a[1]-a[2]-a[3]))
    csvout('attribution.csv',table)
