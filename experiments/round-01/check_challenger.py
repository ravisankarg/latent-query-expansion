"""Independently verify the follow-up queries and evaluate the frozen predictions."""
from predict import NAMES,sha
import numpy as np, json, csv
from pathlib import Path

def verify(ds):
    with np.load('samples/'+ds+'.npz') as f:X,omit=f['X'],f['omit']
    with np.load('followup/'+ds+'.npz') as f: ids,vec=f['ids'],f['vec']
    for v,row,skip in zip(vec,ids,omit):
        s=X@v
        if skip>=0:s[skip]=-np.inf
        assert np.array_equal(np.argsort(-s,kind='stable')[:15],row)
def evaluate(ds,w):
    meta=json.loads(Path('eval/'+ds+'_ids.json').read_text())
    gold=json.loads(Path('eval/'+ds+'.json').read_text())
    with np.load('output/'+ds+'.npz') as f: old=f['ids']
    with np.load('followup/'+ds+'.npz') as f: ids,prop=f['ids'],f['outsider']
    with np.load('probes/'+ds+'.npz') as f: C,ok=f['challenger'],f['passed']
    a=[]
    for i,(q,row,b,u) in enumerate(zip(meta['qid'],ids,old[:,2],old[:,0])):
        true={d for d,y in gold[q].items() if y>0}
        def h(row): return sum(meta['did'][j] in true for j in row)
        n=h(row);gain=n-h(b); vs0=n-h(u)
        ideal=int(ok[i,prop[i]] and h([C[i,prop[i]]]) and h([b[14]])==0)
        w.writerow([ds,q,n,len(true),gain,vs0,ideal,*row])
        a.append([100*n/len(true),100*n/15,100*gain/len(true),100*gain/15,100*ideal/len(true),gain>0,gain==0,gain<0,vs0<0,set(row)!=set(b),ideal])
    return np.array(a)
if __name__=='__main__':
    receipt=json.loads(Path('followup.json').read_text())
    assert sha('challenger.py')==receipt['challenger.py']==Path('followup_plan.sha256').read_text().split()[0]
    for ds in NAMES[:3]:
        assert sha('followup/'+ds+'.npz')==receipt[ds]
        verify(ds)
    with open('followup_queries.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['dataset','query','hits','relevant','dHits_DIFF','dHits_MiniLM','ideal_win']+[f'row{k}' for k in range(1,16)])
        data={ds:evaluate(ds,w) for ds in NAMES[:3]}
    rng=np.random.default_rng(16122026)
    with open('followup_metrics.csv','w',newline='') as f:
        w=csv.writer(f)
        header='sample R15_pct P15_pct dR_pp dP_pp ideal_proposal_dR_pp wins ties losses losses_vs_cosine changed ideal_wins loss_pct loss_cos_pct dR_low95 dR_high95 dP_low95 dP_high95'.split()
        w.writerow(header);print(header)
        for label,group in [*[(d,[m]) for d,m in data.items()],('Test macro',list(data.values()))]:
            a=np.vstack(group); rates=np.mean([m[:,:5].mean(0) for m in group],axis=0)
            counts=a[:,5:].sum(0).astype(int)
            boot=[]
            for m in group:
                u,k=np.unique(m[:,2:4],axis=0,return_counts=True)
                boot.append(rng.multinomial(len(m),k/len(m),size=20000)@u/len(m))
            ci=np.percentile(np.mean(boot,axis=0),[2.5,97.5],axis=0).T.ravel()
            r=[label,*rates,*counts,100*counts[2]/len(a),100*counts[3]/len(a),*ci]
            w.writerow(r);print(r)
