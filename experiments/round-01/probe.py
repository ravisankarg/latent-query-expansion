"""Post-hoc mechanical test. No relevance judgments. Run after predict.py.
Probe each of 45 potential entrants, without choosing the answer using labels.
"""
from predict import NAMES,METHODS,sha
import numpy as np
import json
from pathlib import Path
rules=['Original cosine','DIFF cosine','Corpus tail rank']
def probe(name):
    with np.load('samples/'+name+'.npz') as f:
        X,omit=f['X'],f['omit']
    with np.load('output/'+name+'.npz') as f:
        V=f['vec']; B=f['ids'][:,METHODS.index('DIFF')]
    C=np.zeros((len(B),45),np.int32)
    passed=np.zeros(C.shape,bool)
    angle=np.zeros(C.shape,np.float32)
    pos=np.empty((len(B),len(rules),45),np.int32)
    for i,(q,z,b,skip) in enumerate(zip(V[:,0],V[:,2],B,omit)):
        orig=X@q
        if skip>=0: orig[skip]=-np.inf
        orig[b]=-np.inf
        c=C[i]=np.argsort(-orig,kind='stable')[:45]
        assert len(set(c)|set(b))==60 and skip not in c
        # Rank all 45 by three fixed views. Smaller tail counts indicate
        # a query unusually close from the document's point of view.
        sims=X@X[c].T
        sims[c,np.arange(45)]=-np.inf
        if skip>=0:sims[skip]=-np.inf
        tail=(sims>=orig[c]).sum(0)
        pos[i,0]=np.arange(45)
        pos[i,1]=np.argsort(-(X[c]@z),kind='stable')
        pos[i,2]=np.argsort(tail,kind='stable')
        # Each of the 45 columns independently raises ONE score a little
        # above rank 15, attempting to leave all 59 other scores unchanged.
        A=X[np.r_[b,c]].astype(float)
        s=A@z.astype(float)
        gain=s[14]+1e-4-s[15:]
        dual=np.linalg.pinv(A@A.T,hermitian=True,rcond=1e-9)[:,15:]
        trial=z[:,None]+(A.T@dual)*gain[None,:]
        trial/=np.linalg.norm(trial,axis=0)
        angle[i]=np.rad2deg(np.arccos(np.clip(trial.T@z.astype(float)/np.linalg.norm(z.astype(float)),-1.,1.)))
        # Verify membership of the exact desired set in a dense matrix scan.
        # Require a margin so roundoff or ties cannot approve a borderline set.
        sim=X@trial.astype('float32')
        if skip>=0:sim[skip]=-np.inf
        lowest=np.minimum(sim[b[:14]].min(0),sim[c,np.arange(45)])
        sim[b[:14]]=-np.inf
        sim[c,np.arange(45)]=-np.inf
        passed[i]=(angle[i]<=15)&(lowest>sim.max(0)+1.e-5)
    p=Path('probes')/(name+'.npz')
    np.savez_compressed(p,challenger=C,passed=passed,degrees=angle,order=pos,rules=rules)
    print(name,'verified',passed.sum(),'of',passed.size,flush=True)
    return sha(p)
if __name__=='__main__':
    checks=json.loads(Path('predictions.json').read_text())
    assert all(sha('output/'+ds+'.npz')==checks[ds] for ds in NAMES[:3])
    Path('probes').mkdir(exist_ok=True)
    out={name:probe(name) for name in NAMES[:3]}
    Path('probes.json').write_text(json.dumps({'probe.py':sha('probe.py'),**out},indent=2))
