"""Diagnostic only. Enumerate every swap in a shortlist chosen without labels.
No relevance judgments are loaded. Restricted to the three main tests.
"""
from predict import sha,check,TEST
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,json

def run(ds):
    with np.load('samples/'+ds+'.npz') as f:X,omit=f['X'],f['omit']
    with np.load('results/'+ds+'.npz') as f:
        Z=f['vec'][:,2]; P=f['pool'];scores=f['scores']
    shortlisted=np.zeros((len(P),105),bool);valid=shortlisted.copy()
    for i,(z,p,S,skip) in enumerate(zip(Z,P,scores,omit)):
        ci=np.unique(np.argsort(-S[:,15:],kind='stable')[:,:10])
        shortlisted[i,ci]=True
        doc=p[15+ci]
        A=X[p].astype(float)
        h=A@z
        # Preserve scores on all other 119 pool documents before normalization
        # whenever full rank. A pseudoinverse handles redundant columns.
        W=np.linalg.pinv(A@A.T,hermitian=True,rcond=1e-9)[:,15+ci]
        V=z[:,None]+(A.T@W)*(h[14]+1.e-4-h[15+ci])[None,:]
        V/=np.linalg.norm(V,axis=0)
        sim=X@V.astype('float32')
        if skip>=0:sim[skip]=-np.inf
        floor=np.minimum(sim[p[:14]].min(0),sim[doc,np.arange(len(ci))])
        sim[p[:14]]=-np.inf
        sim[doc,np.arange(len(ci))]=-np.inf
        ok=(floor>sim.max(0)+1e-5)&((V.T@z)/np.linalg.norm(z.astype(float))>=np.cos(np.deg2rad(15)))
        valid[i,ci]=ok
    path=Path('probes')/(ds+'.npz')
    np.savez_compressed(path,shortlist=shortlisted,valid=valid)
    print(ds,int(shortlisted.sum()),int(valid.sum()),flush=True)
    return ds,sha(path)
if __name__=='__main__':
    check()
    main=json.loads(Path('predictions.json').read_text())
    assert all(sha('results/'+ds+'.npz')==main[ds] for ds in TEST)
    Path('probes').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as ex:receipt=dict(ex.map(run,TEST))
    Path('probes.json').write_text(json.dumps(receipt,indent=2))
