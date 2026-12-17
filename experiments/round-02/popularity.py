"""Separate exploratory test fixed independently of Round 2's primary evaluation.

Corpus-only proxy for an inverted softmax. The score estimates how special a
match is for the document by using its similarities with other documents.
All documents outside the 120 candidates still influence the normalizer.
"""
from predict import SETS,TEST,check,sha,rank
from project import project
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
LABELS=['Popularity open','Popularity guarded','Popularity with support']
def one(X,q,z,ids,skip,kernel,Z):
    tau=.04
    total=Z[ids].copy()
    if skip>=0:
        total-=kernel[ids,skip]
        # Recompute if subtracting a dominant excluded term causes cancellation.
        bad=total<Z[ids]*1e-5
        if np.any(bad):
            block=kernel[ids[bad]].copy();block[:,skip]=0
            total[bad]=block.sum(axis=1)
    energy=tau*np.log(np.maximum(1.e-100,total))
    score=.5*(X[ids]@q+X[ids]@z)-.5*energy
    b=ids[:15];a=15+np.argmax(score[15:]);d=10+np.argmin(score[10:15])
    gap=score[a]-score[d]
    # Doubly-supported: do not remove a candidate that already looks
    # stronger according to the unexpanded query, except for tiny ties.
    flags=[gap>0,gap>tau,gap>tau*.5 and (X[ids[a]]-X[ids[d]])@q>=-.005]
    fit=(b,z);fail=False
    if flags[0]:
        target=b.copy();target[d]=ids[a]
        v,ok,angle=project(X,z,target,skip)
        if ok:
            r=rank(X,v,skip);assert set(r)==set(target)
            fit=(r,v)
        else:fail=True
    pairs=[fit if use else (b,z) for use in flags]
    return np.stack([p[0] for p in pairs]),np.stack([p[1] for p in pairs]),flags,fail,ids[a],ids[d],gap
def run(names):
    with np.load('samples/'+names[0]+'.npz') as f:X=f['X']
    kernel=X@X.T
    np.fill_diagonal(kernel,-np.inf)
    kernel/=.04; np.exp(kernel,out=kernel)
    Z=kernel.sum(axis=1,dtype=float)
    digests={}
    for ds in names:
        with np.load('samples/'+ds+'.npz') as f:
            assert np.array_equal(f['X'],X); omit=f['omit']
        # Only the frozen cosine and DIFF vectors and the original candidate rows.
        with np.load('results/'+ds+'.npz') as f:V=f['vec'][:,[0,2]]; pool=f['pool']
        a=[one(X,q,z,ids,s,kernel,Z) for (q,z),ids,s in zip(V,pool,omit)]
        rows,vec,fire,bad,nom,leave,gap=map(np.stack,zip(*a))
        dest=Path('results/'+ds+'_pop.npz')
        np.savez(dest,ids=rows,vec=vec,fire=fire,failed=bad,nom=nom,leave=leave,gap=gap)
        for i,(vv,rr,s) in enumerate(zip(vec,rows,omit)):
            for v,r in zip(vv,rr):
                assert abs(np.linalg.norm(v)-1.)<1e-5
                assert np.array_equal(rank(X,v,s),r)
        print(ds,'verified',len(vec)*len(LABELS),flush=True)
        digests[ds]=sha(dest)
    return digests
if __name__=='__main__':
    check()
    main=json.loads(Path('predictions.json').read_text())
    assert sha('popularity.py')==Path('popularity.sha256').read_text().split()[0]
    assert all(sha('results/'+ds+'.npz')==main[ds] for ds in SETS)
    with ProcessPoolExecutor(max_workers=3) as ex:
        items=ex.map(run,[['arguana'],['nfcorpus','nfcorpus_dev','nfcorpus_train'],['scifact','scifact_train']])
        receipt={d:h for r in items for d,h in r.items()}
    Path('pop_predictions.json').write_text(json.dumps(receipt,indent=2))
