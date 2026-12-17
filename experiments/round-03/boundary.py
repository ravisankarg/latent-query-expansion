"""Post-hoc upper bounds for swaps within fixed cosine gaps of DIFF's cutoff.
Only uses realized DIFF query and the frozen corpus. No input to the ranker.
"""
from score import SETS,TEST,GROUPS,csvout
from pathlib import Path
import numpy as np,json

GAPS=[0.,.001,.002,.005,.010,.020,.030,.050,.1,2.]
def single(ds):
    with np.load('results/'+ds+'.npz') as f:Z=f['vec'][:,2];B=f['ids'][:,2]
    with np.load('samples/'+ds+'.npz') as f:X,omit=f['X'],f['omit']
    meta=json.loads(Path('eval/'+ds+'_ids.json').read_text())
    lab=json.loads(Path('eval/'+ds+'.json').read_text())
    names=meta['did'];ix={s:i for i,s in enumerate(names)}
    R=[]
    for q,z,b,skip in zip(meta['qid'],Z,B,omit):
        d=X@z
        if skip>=0:d[skip]=-np.inf
        pos={k for k,y in lab[q].items() if y>0}
        T={ix[t] for t in pos if t in ix and ix[t]!=skip}
        h=len(T.intersection(b))
        free=sorted([float(d[j]) for j in b[10:] if j not in T])
        add=sorted([float(d[j]) for j in T-set(b)],reverse=True)
        # Easiest possible improvement ejects the weakest unjudged tail member
        # and adds the strongest judged positive outside the actual list.
        need=(free[0]-add[0]) if free and add else np.inf
        hits=np.array(GAPS)>=need
        R.append(np.column_stack([100*hits/len(pos),hits,100*(h+hits)/len(pos)]))
    return np.array(R)
if __name__=='__main__':
    data={d:single(d) for d in SETS}
    rows=[]
    for name,groups in GROUPS.items():
        mats=[np.concatenate([data[d] for d in group]) for group in groups]
        pt=np.mean([m.mean(0) for m in mats],axis=0)
        cnt=np.concatenate(mats)[:,:,1].sum(0)
        for idx,gap in enumerate(GAPS):
            rows.append(dict(sample=name,max_gap=gap,improvable=int(cnt[idx]),ideal_gain_pp=pt[idx,0],ideal_R15_pct=pt[idx,2]))
    csvout('boundary.csv',rows)
