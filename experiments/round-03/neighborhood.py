"""Separate post-hoc diagnostic. No judgments in this file.
Record the scores of DIFF ranks 16 to 120 for the conditional comparison.
Each query is processed using only its own vectors and corpus.
"""
from predict import load,SETS,check,sha,partitions,encode_channels,top
import numpy as np,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
SIGNALS=['Linear','Coverage','Random coverage','Code cosine','Original cosine','DIFF']
def run(ds):
    with np.load('samples/'+ds+'.npz') as f:X,skip=f['X'],f['omit']
    with np.load('results/'+ds+'.npz') as f:V=f['vec'];B=f['ids'][:,2]
    models={};split=partitions(len(X));sel=[];score=[]
    for v,b,om in zip(V,B,skip):
        q,z=v[0],v[2]; d=X@z
        if om>=0:d[om]=-np.inf
        ids=top(d,120);assert np.array_equal(ids[:15],b)
        ids=ids[15:]
        fold=int(split[om]) if om>=0 else 0
        if fold not in models:models[fold]=load(ds.split('_')[0],fold)
        a,r=models[fold]
        # Average across both independent initializations and five possible leavers.
        L,C,_,CS,_=map(np.stack,zip(*(encode_channels(m,q,b,om) for m in a)))
        R=np.stack([encode_channels(m,q,b,om)[1] for m in r])
        sel.append(ids)
        score.append(np.stack([L.mean(0)[ids],C.mean((0,1))[ids],R.mean((0,1))[ids],CS.mean(0)[ids],X[ids]@q,d[ids]]))
    p='checks/'+ds+'.npz'
    np.savez_compressed(p,ids=np.array(sel,dtype='int32'),scores=np.stack(score),names=SIGNALS)
    print(ds,len(sel),'done',flush=True)
    return ds,sha(p)
if __name__=='__main__':
    check()
    Path('checks').mkdir(exist_ok=True)
    for p,m in json.loads(Path('training.json').read_text()).items():assert sha(p)==m['sha']
    pred=json.loads(Path('predictions.json').read_text())
    assert all(sha('results/'+ds+'.npz')==pred[ds] for ds in SETS)
    with ProcessPoolExecutor(max_workers=5) as ex:
        digests=dict(ex.map(run,['arguana','nfcorpus_train','scifact_train','nfcorpus','scifact','nfcorpus_dev']))
    Path('checks.json').write_text(json.dumps(digests,indent=2))
