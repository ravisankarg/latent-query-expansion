"""Post-scoring comparison on near-tied missed items. See MATCH.md."""
import numpy as np,json,csv
from pathlib import Path
from score import SETS,GROUPS,csvout,sha
def run(ds):
    with np.load('checks/'+ds+'.npz') as f:R,S,names=f['ids'],f['scores'],list(f['names'])
    meta=json.loads(Path('eval/'+ds+'_ids.json').read_text())
    gold=json.loads(Path('eval/'+ds+'.json').read_text());did=meta['did']
    full=[]; counts=[];detail=[]
    for ids,s,q in zip(R,S,meta['qid']):
        pos=np.asarray([gold[q].get(did[z],0)>0 for z in ids])
        trials=[]
        for i in np.flatnonzero(pos):
            up=np.flatnonzero((~pos)&(s[-1]>s[-1,i]))
            dn=np.flatnonzero((~pos)&(s[-1]<s[-1,i]))
            if not len(up) or not len(dn):continue
            a,b=up[-1],dn[0]
            if max(s[-1,a]-s[-1,i],s[-1,i]-s[-1,b])>.005:continue
            gap=s[:,i,None]-s[:,[a,b]]
            test=((gap>0)+.5*(gap==0)).mean(1)
            assert test[-1]==.5
            trials.append(test)
        if trials:
            full.append(100*np.mean(trials,axis=0));counts.append(len(trials))
            detail.append(dict(dataset=ds,qid=q,triplets=len(trials),**dict(zip(names,full[-1]))))
    return np.vstack(full),sum(counts),names,detail
def main():
    sha1=json.loads(Path('checks.json').read_text())
    assert all(sha('checks/'+d+'.npz')==sha1[d] for d in SETS)
    data={d:run(d) for d in SETS}
    csvout('matched_query.csv',[r for d in SETS for r in data[d][-1]])
    rng=np.random.default_rng(15993)
    summary=[]
    for sample,groups in GROUPS.items():
        mats=[np.vstack([data[d][0] for d in g]) for g in groups]
        N=sum(len(m) for m in mats);num=sum(data[d][1] for g in groups for d in g)
        names=data[SETS[0]][2]+['Coverage minus linear','Coverage minus random']
        pts=[]; boot=[]
        for m in mats:
            y=np.column_stack((m,m[:,1]-m[:,0],m[:,1]-m[:,2]))
            pts.append(y.mean(0));sims=[]
            for _ in range(100):
                a=rng.integers(len(y),size=(200,len(y)))
                sims.append(y[a].mean(1))
            boot.append(np.vstack(sims))
        est=np.mean(pts,axis=0);low,hi=np.percentile(np.mean(boot,axis=0),[2.5,97.5],axis=0)
        for j,name in enumerate(names):
            summary.append(dict(sample=sample,method=name,queries=N,triplets=num,estimate=est[j],low95=low[j],high95=hi[j]))
    csvout('matched.csv',summary)
if __name__=='__main__':main()
