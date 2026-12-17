"""Try the complete one-query prototype and compare with frozen results."""
from expand import Expander
from predict import METHODS
import numpy as np
for ds in ('nfcorpus','scifact'):
    with np.load('samples/'+ds+'.npz') as f:X,Q=f['X'],f['Q']
    with np.load('results/'+ds+'.npz') as f:ids,V=f['ids'],f['vec']
    engine=Expander(X)
    j=METHODS.index('Coverage guarded')
    for i in np.linspace(0,len(Q)-1,32,dtype=int):
        v,r=engine.expand(Q[i])
        assert np.array_equal(r,ids[i,j]) and np.allclose(v,V[i,j],atol=1.e-6)
    print(ds,'32/32 matched',flush=True)
