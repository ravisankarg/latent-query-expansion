"""Exploratory second stage, after the primary evaluation.
Use the union of each of the eight orderings' first ten outsiders (always
within the frozen pool), without privileging any individual score. Compare
two fixed policies. Fit on vectors alone, with no relevance judgments.
"""
from predict import SETS,check,rank,sha
from project import project
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,json
LABELS=['Reconstruction open','Reconstruction guarded']

def operate(X,q,z,ids,values,skip):
    choices=15+np.unique(np.argsort(-values[:,15:],kind='stable')[:,:10])
    D=X[ids].astype('float64')
    # f(w)=||q-D.T w||^2+||w||^2. Removing a row i increases min f
    # by w_i^2/H_ii, where H=(D D.T+I)^-1 and w=H D q.
    # Use its signed square root, so a negative contribution does not
    # look like a strong positive match.
    H=np.linalg.inv(D@D.T+np.eye(len(D)))
    u=(H@(D@q))/np.sqrt(np.diag(H))
    orig=D@q; base=D@z
    adj=(u-u.mean())*base.std()/max(1.e-7,u.std())
    score=.5*base+.25*orig+.25*adj
    a=choices[np.argsort(-score[choices],kind='stable')[:2]]
    b=10+np.argsort(score[10:15],kind='stable')[:2]
    gap=score[a]-score[b]
    out=[]
    # The two-swap control is unrestricted by corroboration. The guarded
    # version proposes only the first and requires a strict margin plus
    # support from at least half the orderings.
    for m in range(2):
        num=int((gap>0).sum()) if not m else int(gap[0]>.025 and np.sum(values[:,a[0]]>values[:,b[0]])>=4)
        t=ids[:15].copy();v=z;failed=False;rows=t.copy()
        if num:
            t[b[:num]]=ids[a[:num]]
            v,ok,deg=project(X,z,t,skip)
            if ok:
                rows=rank(X,v,skip)
                assert set(rows)==set(t) and deg<=15.
            else:failed=True;v=z
        out.append((rows,v,num,failed))
    return *map(np.stack,zip(*out)),ids[a],ids[b],gap

def run(ds):
    with np.load('samples/'+ds+'.npz') as f:X,omit=f['X'],f['omit']
    with np.load('results/'+ds+'.npz') as f:V=f['vec'][:,[0,2]];pool=f['pool'];S=f['scores']
    seq=[operate(X,q,z,idx,values,skip) for (q,z),idx,values,skip in zip(V,pool,S,omit)]
    r,v,fire,bad,nom,leave,gap=map(np.stack,zip(*seq))
    dest=Path('results/'+ds+'_rec.npz')
    np.savez(dest,ids=r,vec=v,fire=fire,failed=bad,nom=nom,leave=leave,gap=gap)
    for vv,rr,s in zip(v,r,omit):
        for q,row in zip(vv,rr):
            assert abs(np.linalg.norm(q)-1.)<1.e-5
            assert np.array_equal(rank(X,q,s),row)
    print(ds,'verified',len(r)*len(LABELS),flush=True)
    return ds,sha(dest)
if __name__=='__main__':
    check()
    main=json.loads(Path('predictions.json').read_text())
    assert sha('reconstruction.py')==Path('reconstruction.sha256').read_text().split()[0]
    assert all(sha('results/'+d+'.npz')==main[d] for d in SETS)
    with ProcessPoolExecutor(max_workers=3) as ex:receipt=dict(ex.map(run,SETS))
    Path('rec_predictions.json').write_text(json.dumps(receipt,indent=2))
