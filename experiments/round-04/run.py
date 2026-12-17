"""Persist all predictions before grading either the real or synthetic test sets."""
from policy import *
from audit import TEST,SETS
import csv
def lockcheck():
    for filename in ['inputs.sha256','generation.sha256','features.sha256','frozen.sha256']:
        for line in Path(filename).read_text().splitlines():
            h,file=line.split()
            assert sha(file)==h,file
def params(name):
    p=checkpoint(name)
    p['select_cutoff']=select_cutoff(name,p)
    return p
def saveout(name,results):
    ids,V,nom,fired,bad,pool=map(np.stack,zip(*results))
    assert np.allclose(np.linalg.norm(V,axis=2),1.,atol=1.e-5)
    filename='results/'+name+'.npz'
    np.savez(filename,methods=NAMES,ids=ids,vec=V,nominees=nom,proposed=fired,failed=bad,pool=pool)
    return name,sha(filename)
def real(ds):
    t=time.monotonic()
    corpus=ds.split('_')[0];X=np.load('corpus/'+corpus+'.npy')
    with np.load('samples/'+ds+'.npz') as f:
        Q,omit=f['Q'],f['omit'];assert np.array_equal(X,f['X'])
    nfolds=3 if np.any(omit>=0) else 1
    states=[model(key(corpus,f)) for f in range(nfolds)]
    folds=np.zeros(len(Q),int)
    for i,sk in enumerate(omit):
        if sk>=0:
            excluded=[k for k,s in enumerate(states) if s['parts'][sk]==3]
            assert len(excluded)==1
            folds[i]=excluded[0]
    done=[None]*len(Q);num=0
    for f in range(nfolds):
        g=Gallery(X,states[f]);p=params(key(corpus,f))
        for i in np.flatnonzero(folds==f):
            done[i]=predict(g,Q[i],int(omit[i]),p)
            num+=1
            if num%500==0:print('real',ds,num,len(Q),round(time.monotonic()-t,2),flush=True)
    print('real complete',ds,len(Q),round(time.monotonic()-t,1),flush=True)
    return saveout(ds,done)
def artificial(ds):
    t=time.monotonic()
    name=key(ds,0);X=np.load('corpus/'+ds+'.npy')
    g=Gallery(X,model(name));p=params(name)
    dest={}
    pairfile='pairs/'+name+'.npz'
    assert sha(pairfile)==json.loads(Path('corruption.json').read_text())[name]['digest']
    with np.load(pairfile) as f:
        for family in ['mask','noise','shift']:
            Q=f[family+'2']
            outputs=[predict(g,q,-1,p) for q in Q]
            n,h=saveout(ds+'_'+family,outputs);dest[n]=h
            print('synthetic',n,len(Q),round(time.monotonic()-t,2),flush=True)
    return dest
if __name__=='__main__':
    lockcheck()
    Path('results').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        tests=[ex.submit(artificial,d) for d in ['arguana','scifact','nfcorpus']]
        realruns=[ex.submit(real,d) for d in ['nfcorpus_train','arguana','scifact_train','nfcorpus','scifact','nfcorpus_dev']]
        realhash=dict(r.result() for r in realruns)
        Path('predictions.json').write_text(json.dumps(realhash,indent=2))
        synthash={d:h for r in tests for d,h in r.result().items()}
        Path('synthetic_predictions.json').write_text(json.dumps(synthash,indent=2))
