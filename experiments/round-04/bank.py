"""Train overcomplete dictionaries and create grouped source splits. Reads X only."""
from dictionary import np,fit,solve,unit_rows,build,SEEDS
from prepare import sha
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import time,json
# ArguAna uses three folds for the benchmark equal-row exclusion.
TASKS=[('arguana',f) for f in range(3)]+[('nfcorpus',0),('scifact',0)]
def key(ds,fold):return f'{ds}_{fold}'
def split(X,blocked,fold):
    # Connected components of near-duplicates keep source variants together.
    n=len(X)
    groups=connected_components(csr_matrix(X@X.T>=.995),directed=False)[1]
    idx=np.random.default_rng(719).permutation(groups.max()+1)
    out=idx[groups]%3==fold if blocked else np.zeros(n,bool)
    usable=np.setdiff1d(np.unique(groups),np.unique(groups[out]))
    perm=np.random.default_rng(8261+fold).permutation(usable)
    dev,test,trn=np.split(perm,[int(.20*len(perm)),int(.40*len(perm))])
    # 0 fit, 1 calibration, 2 held-out test, 3 excluded group.
    masks=np.full(n,3,dtype='int8')
    for j,g in enumerate((trn,dev,test)):masks[np.isin(groups,g)]=j
    assert np.array_equal(out,masks==3)
    return masks,groups
def task(t):
    ds,f=t;name=key(ds,f)
    X=np.load('corpus/'+ds+'.npy')
    parts,groups=split(X,ds=='arguana',f)
    train=parts==0
    d={'parts':parts,'groups':groups}
    for k,seed in enumerate(SEEDS):
        mu,D,hist=fit(X,train,seed)
        # Apply a fixed dictionary to each document independently. No exposure of
        # source code indices, masks or generator coefficients to the scorer.
        A=solve(unit_rows(X.astype(float)-mu),D).astype('float32')
        d['D'+str(k)]=D;d['A'+str(k)]=A;d['mu']=mu
        print(name,k,round(hist[0]['objective'],4),round(hist[-1]['objective'],4),flush=True)
    path='models/'+name+'.npz'
    np.savez(path,**d)
    return name,dict(sha=sha(path),n_groups=len(set(groups)),parts=np.bincount(parts,minlength=4).tolist())
if __name__=='__main__':
    build()
    Path('models').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=5) as ex:
        bank=dict(ex.map(task,TASKS))
    Path('banks.json').write_text(json.dumps(bank,indent=2))
