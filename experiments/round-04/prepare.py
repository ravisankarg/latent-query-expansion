"""Separate unlabeled document matrices from the query inputs, check fingerprints."""
import numpy as np
import hashlib,json
from pathlib import Path
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
if __name__=='__main__':
    Path('corpus').mkdir(exist_ok=True)
    for line in Path('inputs.sha256').read_text().splitlines():
        h,p=line.split()
        assert sha(p)==h,p
    for name in ['nfcorpus','scifact','arguana']:
        with np.load('samples/'+name+'.npz') as f:X=f['X']
        assert X.shape[1]==384 and np.allclose(np.linalg.norm(X,axis=1),1.,atol=1.e-5)
        np.save('corpus/'+name+'.npy',X)
        print(name,X.shape)
