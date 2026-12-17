from features import *
from bank import TASKS,key,ProcessPoolExecutor
import time
def run(t):
    ds,fold=t;name=key(ds,fold)
    state=model(name);parts=state['parts']
    X=np.load('corpus/'+ds+'.npy')
    file='pairs/'+name+'.npz'
    assert sha(file)==json.loads(Path('corruption.json').read_text())[name]['digest']
    start=time.time();receipts={}
    with np.load(file) as f:
        # Fit and calibrate before any synthetic test evaluation.
        for k in [0,1]:
            inc=np.flatnonzero(parts<=k);Y=X[inc]
            matched=f['s'+str(k)]
            assert np.all(parts[matched]==k)
            ue=Gallery(Y,state,inc)
            for noise in ['mask','noise']:
                Q=f[noise+str(k)]
                feats=np.empty((len(Q),WIDTH,len(COLUMNS)),dtype='float32')
                rank=np.full(len(Q),-1,dtype=int)
                for j,q in enumerate(Q):
                    ids,feats[j],_,_,_=ue.extract(q)
                    r=np.flatnonzero(inc[ids]==matched[j])
                    if len(r):rank[j]=int(r[0])
                dest=f'features/{name}_{k}_{noise}.npz'
                np.savez(dest,values=feats,rank=rank)
                receipts[dest]=sha(dest)
                print(name,k,noise,len(Q),int((rank>=0).sum()),round(time.time()-start,2),flush=True)
    return receipts
if __name__=='__main__':
    Path('features').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=5) as ex:
        allfiles={k:v for res in ex.map(run,TASKS) for k,v in res.items()}
    Path('features.json').write_text(json.dumps(allfiles,indent=2))
