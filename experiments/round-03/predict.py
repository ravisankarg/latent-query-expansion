from fit import sha
from expand import *
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,time
TEST=['nfcorpus','scifact','arguana']
SETS=TEST+['nfcorpus_dev','scifact_train','nfcorpus_train']
def load(ds,fold):
    def get(seed,kind):
        with np.load(f'models/{ds}_{fold}_{seed}_{kind}.npz') as f:
            return channel_data(f['A'],f['mean'],f['D'])
    return [[get(seed,k) for seed in SEEDS] for k in ['learned','random']]
def run(ds):
    t=time.monotonic()
    with np.load('samples/'+ds+'.npz') as f:X,Q,omit=f['X'],f['Q'],f['omit']
    corpus=ds.split('_')[0]
    if corpus!=ds:
        with np.load('samples/'+corpus+'.npz') as f:assert np.array_equal(f['X'],X)
    split=partitions(len(X));models={}
    seq=[]
    for i,(q,skip) in enumerate(zip(Q,omit)):
        fold=int(split[skip]) if skip>=0 else 0
        if fold not in models:models[fold]=load(corpus,fold)
        seq.append(retrieve(X,q,int(skip),models[fold]))
        if (i+1)%300==0:print(ds,i+1,len(Q),round(time.monotonic()-t,2),flush=True)
    ids,vec,fails,choices,noms,info=map(np.stack,zip(*seq))
    p='results/'+ds+'.npz'
    np.savez(p,methods=METHODS,ids=ids.astype('int32'),vec=vec,failed=fails,choices=choices,
             nominees=noms.astype('int32'),diagnostics=info)
    print(ds,'done',len(Q),round(time.monotonic()-t,2),flush=True)
    return ds,sha(p)
def check():
    for p,h in json.loads(Path('locked.json').read_text()).items():assert sha(p)==h,p
    for line in Path('fit.sha256').read_text().splitlines():
        h,p=line.split();assert sha(p)==h,p
if __name__=='__main__':
    check()
    for p,m in json.loads(Path('training.json').read_text()).items():assert sha(p)==m['sha'],p
    Path('results').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=5) as ex:
        pred=dict(ex.map(run,['arguana','nfcorpus_train','scifact_train','nfcorpus','scifact','nfcorpus_dev']))
    Path('predictions.json').write_text(json.dumps(pred,indent=2))
