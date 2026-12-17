"""Requires only unlabeled arrays in samples/. Produces deterministic exact-scan predictions."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import sys, hashlib,json,time
from pathlib import Path
import numpy as np
from baseline import top, unit, diff
import subspace,alternate,spectral
NAMES=['nfcorpus','scifact','arguana','nfcorpus_dev','scifact_train','nfcorpus_train']
METHODS=['MiniLM','Rocchio','DIFF','Spectral gate','Spectral open','Local filter','Fisher contrast']
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def run(name):
    start=time.perf_counter()
    with np.load(Path('samples')/(name+'.npz'),allow_pickle=False) as f:
        X,Q,omit=(f[k] for k in ['X','Q','omit'])
    assert X.shape[1]==Q.shape[1]==384 and np.allclose(np.linalg.norm(X,axis=1),1,atol=1.e-5)
    X.setflags(write=False)
    state=spectral.prepare(X)
    n=len(Q)
    ids=np.empty((n,len(METHODS),15),dtype='int32')
    vec=np.empty((n,len(METHODS),384),dtype='float32')
    for i,(raw,skip) in enumerate(zip(Q,omit)):
        q=unit(raw)
        A=X if skip<0 else np.delete(X,skip,axis=0)
        A.setflags(write=False)
        u=top(np.clip(A@q,-1.,1.))
        anchors=A[u[:5]]
        pr=unit(q+.5*anchors.mean(0))
        z=diff(q,anchors)
        B=top(A@z)
        spec,opened=spectral.rank(A,q,z,B,state,None if skip<0 else X[skip])
        loc=subspace.rank(A,q,z,B,None)
        fish=alternate.rank(A,q,z,B,None)
        results=[(u,q),(top(A@pr),pr),(B,z),spec,opened,loc,fish]
        for j,(ii,v) in enumerate(results):
            assert len(set(ii))==15 and np.isclose(np.linalg.norm(v),1.,atol=1.e-5)
            if j>=3:
                assert set(top(A@v))==set(ii)
            if j in (3,5,6):
                assert set(B[:10])<=set(ii) and len(set(ii)-set(B))<=1
            ids[i,j]=ii if skip<0 else ii+(ii>=skip)
            vec[i,j]=v
        if (i+1)%500==0: print(name,i+1,'of',n,flush=True)
    dest=Path('output')/(name+'.npz')
    np.savez(dest,names=METHODS,ids=ids,vec=vec)
    print(name,n,'completed, seconds',round(time.perf_counter()-start,1),flush=True)
    return sha(dest)
if __name__=='__main__':
    lock=json.loads(Path('locked.json').read_text())
    assert all(sha(k)==val for k,val in lock.items())
    Path('output').mkdir(exist_ok=True)
    outputs={name:run(name) for name in NAMES}
    Path('predictions.json').write_text(json.dumps(outputs,indent=2))
