from dictionary import *
import time,json,hashlib
from concurrent.futures import ProcessPoolExecutor
NAMES=['nfcorpus','scifact','arguana']
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def worker(task):
    ds,fold,seed=task
    with np.load('samples/'+ds+'.npz') as f:X=f['X']
    fitrows=partitions(len(X))!=fold
    m,D,history=fit(X,fitrows,seed)
    print('learned',ds,fold,seed,round(history[0]['objective'],5),round(history[-1]['objective'],5),flush=True)
    T={}
    for name,d in [('learned',D),('random',init(seed))]:
        a,info=pack(X,fitrows,m,d)
        if name=='learned':info['history']=history
        p=f'models/{ds}_{fold}_{seed}_{name}.npz'
        np.savez(p,mean=m,D=d,A=a)
        T[p]=dict(sha=sha(p),measurements=info,ntrain=int(fitrows.sum()))
    print('finished',ds,fold,seed,round(info['mean_active'],2),flush=True)
    return T
if __name__=='__main__':
    build()
    Path('models').mkdir(exist_ok=True)
    tasks=[]
    for ds in NAMES:
        with np.load('samples/'+ds+'.npz') as f:folds=[0,1,2] if np.any(f['omit']>=0) else [0]
        tasks.extend((ds,fold,seed) for fold in folds for seed in SEEDS)
    # Train the same three-fold scheme for queries with no omitted row using
    # the first pair. A different held-out fold is used only to exclude self.
    tasks.sort(key=lambda row:row[0])
    with ProcessPoolExecutor(max_workers=5) as ex:
        results={key:val for pair in ex.map(worker,tasks) for key,val in pair.items()}
    Path('training.json').write_text(json.dumps(results,indent=2))
