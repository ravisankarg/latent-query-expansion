from prototype import *
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    for ds in ['nfcorpus','scifact']:
        with np.load('samples/'+ds+'.npz') as f:X=f['X'];Q=f['Q']
        dest=Path(tmp)/(ds+'.npz')
        if ds=='nfcorpus':train_index(X,dest)
        else:export(ds+'_0',X,dest)
        model=Retriever(dest)
        with np.load('results/'+ds+'.npz') as f:
            idx=f['methods'].tolist().index('Mask guarded');R=f['ids'][:,idx];V=f['vec'][:,idx]
        for i in np.linspace(0,len(Q)-1,32,dtype=int):
            v,r=model.expand(Q[i])
            assert np.array_equal(R[i],r) and np.allclose(V[i],v,atol=1e-6)
        print(ds,'matched 32/32',flush=True)
