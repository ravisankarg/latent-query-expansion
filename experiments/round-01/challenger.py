"""Exploratory follow-up on the three test sets. No access to judgments.

Use only the original query, the DIFF query, the DIFF list, the 45 cosine
outsiders and the gallery. Compare every candidate to its own neighbors.
Return DIFF unless the same outsider beats all 59 alternatives in both views,
and the one-document exchange can be verified through an exact rescan.
"""
from predict import NAMES,METHODS,sha
from pathlib import Path
import numpy as np, json

def neighbors(X):
    # Keep one spare neighbor for the BEIR exclusion.
    out=np.empty((len(X),21),np.int32)
    for i in range(0,len(X),256):
        s=X[i:i+256]@X.T
        s[np.arange(len(s)),np.arange(i,i+len(s))]=-np.inf
        out[i:i+len(s)]=np.argsort(-s,axis=1,kind='stable')[:,:21]
    return out

def test(ds):
    with np.load('samples/'+ds+'.npz') as f:
        X,omit=f['X'],f['omit']
    with np.load('output/'+ds+'.npz') as f:
        V=f['vec']; B=f['ids'][:,METHODS.index('DIFF')]
    with np.load('probes/'+ds+'.npz') as f:
        C=f['challenger']
    nn=neighbors(X)
    rows=B.copy()
    vec=V[:,2].copy()
    top=np.empty((len(B),2),np.int32)
    proposal=np.empty(len(B),np.int32)
    for i,(q,z,b,c,skip) in enumerate(zip(V[:,0],V[:,2],B,C,omit)):
        ids=np.r_[b,c]; A=X[ids].astype(float)
        nearby=nn[ids]
        keep=(nearby!=skip)
        nbr=nearby[keep&(keep.cumsum(1)<=20)].reshape(60,20)
        mean=X[nbr].reshape(60,10,2,-1).mean(1,dtype=float)
        h=A[:,None,:]-mean
        score=(h@q)/np.maximum(np.linalg.norm(h,axis=2),1e-9)
        best=top[i]=score.argmax(0)
        proposal[i]=score[15:].mean(1).argmax()
        j=int(best[0])
        if j<15 or best[1]!=j:continue
        if np.any(score[j] <= np.delete(score,j,0).max(0)):continue
        # Same fixed perturbation as the diagnostic, now only for the selected document.
        coeff=np.linalg.pinv(A@A.T,hermitian=True,rcond=1e-9)[:,j]
        v=z+(A.T@coeff)*(1e-4+(A[14]-A[j])@z)
        v=v/np.linalg.norm(v)
        if v@z/np.linalg.norm(z.astype(float))<np.cos(np.deg2rad(15.)):continue
        v=v.astype('float32')
        sim=X@v
        if skip>=0:sim[skip]=-np.inf
        result=np.argsort(-sim,kind='stable')[:16]
        if sim[result[14]]-sim[result[15]]<=1e-5:continue
        if set(result[:15])!=set(np.r_[b[:14],ids[j]]):continue
        rows[i]=result[:15];vec[i]=v
    out=Path('followup')/(ds+'.npz')
    np.savez_compressed(out,ids=rows,vec=vec,winners=top,outsider=proposal)
    print(ds,'changed',sum(set(b)!=set(a) for b,a in zip(B,rows)),flush=True)
    return sha(out)
if __name__=='__main__':
    checks=json.loads(Path('probes.json').read_text())
    preds=json.loads(Path('predictions.json').read_text())
    assert all(sha('probes/'+ds+'.npz')==checks[ds] and sha('output/'+ds+'.npz')==preds[ds] for ds in NAMES[:3])
    Path('followup').mkdir(exist_ok=True)
    out={name:test(name) for name in NAMES[:3]}
    Path('followup.json').write_text(json.dumps({'challenger.py':sha('challenger.py'),**out},indent=2))
