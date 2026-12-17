"""Optional consistency check against 96 evenly spaced test examples per method."""
from predict import TEST,METHODS
from expand import Expander
import numpy as np
for ds in TEST:
    with np.load('samples/'+ds+'.npz') as f:X,Q,omit=f['X'],f['Q'],f['omit']
    with np.load('results/'+ds+'.npz') as f:ids=f['ids']
    for method,reference in [('graph','Graph walk'),('split','Split covariance')]:
        engine=Expander(X,method)
        for i in np.linspace(0,len(Q)-1,32,dtype=int):
            v,r=engine.expand(Q[i],int(omit[i]))
            assert np.array_equal(r,ids[i,METHODS.index(reference)]),(ds,i,reference)
        print(ds,method,'matched 32 of 32',flush=True)
