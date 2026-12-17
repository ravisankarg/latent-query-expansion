"""Freeze predictions from normalized vectors alone, then score in a separate program."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import hashlib,json,time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from baseline import unit,diff,top
from project import project
import axes,bayes,graph
TEST=['nfcorpus','scifact','arguana']
SETS=TEST+['nfcorpus_dev','scifact_train','nfcorpus_train']
VIEWS=['Split covariance','Sparse axes','Graph walk','Two facets']
METHODS=['MiniLM','Rocchio','DIFF','SoftCentroid']+VIEWS+['Consensus open','Consensus','Cosine rescue']
ROOT=Path('results')
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check():
    hashes=json.loads(Path('locked.json').read_text())
    for path,h in hashes.items():assert sha(path)==h,path
def rank(X,v,skip):
    s=X@v
    if skip>=0:s[skip]=-np.inf
    return top(s,15)

def one(X,raw,skip,states):
    q=unit(raw)
    sim=np.clip(X@q,-1.,1.)
    if skip>=0:sim[skip]=-np.inf
    order=top(sim,120)
    F=X[order[:5]]
    z=diff(q,F)
    base=rank(X,z,skip)
    roc=unit(q+.5*F.mean(0))
    weights=np.exp((sim[order[:3]]-sim[order[0]])/.05)
    soft=unit(.5*q+.5*((weights/weights.sum())@F[:3]))
    ids=np.r_[base,order[~np.isin(order,base)][:105]]
    assert len(set(ids))==120 and skip not in ids
    raw_views=np.stack([*axes.score(X,q,z,ids,skip,states[0]),
                        graph.score(X,q,z,ids,skip,states[1]),
                        bayes.score(X,q,z,ids,skip,states[2])]).astype(float)
    assert np.isfinite(raw_views).all()
    # Match score spreads to the DIFF cosine spread within this candidate pool.
    # A robust average prevents one large score from deciding a pair by itself.
    orig=sim[ids]
    dz=X[ids]@z
    scale=np.maximum(np.std(raw_views,axis=1,keepdims=True),1.e-6)
    views=(raw_views-raw_views.mean(1,keepdims=True))*max(dz.std(),1.e-6)/scale
    fused=np.median(views,axis=0)
    results=[(order[:15],q),(rank(X,roc,skip),roc),(base,z),(rank(X,soft,skip),soft)]
    proposed=[]; failures=[]; decisions=[];cache={}
    def apply(a,b,fire):
        proposed.append((ids[a],ids[b]));decisions.append(int(fire))
        if not fire:
            results.append((base,z));failures.append(0);return
        key=(a,b)
        if key not in cache:
            desired=base.copy(); desired[b]=ids[a]
            v,ok,angle=project(X,z,desired,skip)
            if ok:
                r=rank(X,v,skip)
                assert set(r)==set(desired) and angle<=15
                cache[key]=(r,v,0)
            else:cache[key]=(base,z,1)
        r,v,bad=cache[key]
        results.append((r,v));failures.append(bad)
    for s in [*views,fused]:
        a=int(s[15:].argmax()+15); b=int(s[10:15].argmin()+10)
        apply(a,b,s[a]>s[b])
    # Primary guarded method. Same pair as consensus open.
    delta=views[:,a]-views[:,b]
    apply(a,b,(fused[a]-fused[b]>.010) and (np.sum(delta>.003)>=3))
    # Independent safety-oriented alternative. Only rescue a displaced
    # original top-15 result by exchanging an item promoted by DIFF.
    candidate=np.flatnonzero(np.isin(ids[15:],order[:15]))+15
    drop=np.flatnonzero(~np.isin(base[10:15],order[:15]))+10
    if len(candidate) and len(drop):
        a=candidate[fused[candidate].argmax()]; b=drop[fused[drop].argmin()]
        apply(a,b,(fused[a]>fused[b]) and (np.sum(views[:,a]>views[:,b])>=3))
    else:
        proposed.append((-1,-1));failures.append(0);decisions.append(0);results.append((base,z))
    probe=np.vstack([orig,dz,X[ids]@soft,views,fused])
    assert len(results)==len(METHODS)
    return (np.stack([t[0] for t in results]),np.stack([t[1] for t in results]),ids,
            probe,np.array(proposed),np.array(failures),np.array(decisions))

def run(names):
    begin=time.monotonic()
    with np.load('samples/'+names[0]+'.npz') as f:X=f['X']
    assert X.shape[1]==384 and np.allclose(np.linalg.norm(X,axis=1),1,atol=1e-5)
    X.setflags(write=False)
    states=[m.prepare(X) for m in [axes,graph,bayes]]
    print(names[0],'precomputed',round(time.monotonic()-begin,2),flush=True)
    out={}
    for name in names:
        with np.load('samples/'+name+'.npz') as f:
            assert np.array_equal(X,f['X'])
            Q,omit=f['Q'],f['omit']
        seq=[]
        for i,(raw,skip) in enumerate(zip(Q,omit)):
            seq.append(one(X,raw,int(skip),states))
            if (i+1)%400==0:print(name,i+1,'of',len(Q),round(time.monotonic()-begin,1),flush=True)
        r,v,pool,s,pairs,bad,decisions=map(np.stack,zip(*seq))
        assert np.allclose(np.linalg.norm(v,axis=-1),1.,atol=1.e-5)
        p=ROOT/(name+'.npz')
        np.savez(p,ids=r.astype('int32'),vec=v,pool=pool.astype('int32'),scores=s,
                 pairs=pairs.astype('int32'),failed=bad.astype('int8'),fire=decisions.astype('int8'),
                 methods=METHODS)
        out[name]=sha(p)
        print('completed',name,len(r),round(time.monotonic()-begin,1),flush=True)
    return out
if __name__=='__main__':
    check();ROOT.mkdir(exist_ok=True)
    parts=[['arguana'],['nfcorpus','nfcorpus_dev','nfcorpus_train'],['scifact','scifact_train']]
    with ProcessPoolExecutor(max_workers=3) as ex:
        digests={ds:h for item in ex.map(run,parts) for ds,h in item.items()}
    Path('predictions.json').write_text(json.dumps(digests,indent=2))
