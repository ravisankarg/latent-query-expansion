"""Signed overcomplete sparse coding. Corpus-only fit with fixed seeds."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[k]='1'
import numpy as np, ctypes, subprocess
from scipy.sparse import csr_matrix
from pathlib import Path
from functools import lru_cache
from numpy.ctypeslib import ndpointer

PENALTY=.085
EPOCHS=10
SEEDS=[217,701]
FOLDS=3
HERE=Path(__file__).resolve().parent

def build():
    subprocess.run(['g++','-O3','-ffp-contract=off','-std=c++17','-fPIC','-shared',
                    str(HERE/'lasso.cpp'),'-o',str(HERE/'liblasso.so')],check=True)
@lru_cache(maxsize=1)
def lib():
    if not (HERE/'liblasso.so').is_file():build()
    fn=ctypes.CDLL(str(HERE/'liblasso.so')).encode
    arr=ndpointer(dtype=np.float64,ndim=2,flags=('C_CONTIGUOUS','ALIGNED'))
    fn.argtypes=[ctypes.c_int,ctypes.c_int,arr,arr,arr,ctypes.c_double,ctypes.c_double,ctypes.c_int]
    fn.restype=None
    return fn
def unit_rows(X):
    return X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12)
def init(seed,p=384):
    rng=np.random.default_rng(seed)
    return np.ascontiguousarray(np.vstack([np.linalg.qr(rng.normal(size=(p,p)))[0] for _ in range(2)]))
def solve(Y,D,A=None,training=False,gram=None):
    if gram is None:gram=D@D.T
    C=Y@D.T
    if A is None:A=np.zeros(C.shape,dtype=np.float64)
    assert C.shape==A.shape and gram.shape==(D.shape[0],D.shape[0]) and A.flags.writeable
    lib()(len(Y),len(D),gram,C,A,PENALTY,1.e-4 if training else 2.e-6,12 if training else 50)
    return A
def metrics(Y,D,A):
    S=csr_matrix(A)
    err=Y-S@D; norm2=np.sum(err**2,axis=1)
    obj=.5*norm2+PENALTY*np.abs(A).sum(1)
    return dict(objective=float(obj.mean()),reconstruction_pct=100*(1.-float(norm2.mean())),
                mean_active=float(S.nnz/len(A)),dead_atoms=int((S.getnnz(axis=0)==0).sum()))
def fit(X,eligible,seed):
    """Only rows eligible for dictionary estimation contribute to mean and atoms."""
    mu=X[eligible].mean(0,dtype=np.float64)
    Y=unit_rows(X[eligible].astype(float)-mu)
    D=init(seed,Y.shape[1]); A=None;history=[]
    for t in range(EPOCHS):
        A=solve(Y,D,A,training=True)
        history.append(metrics(Y,D,A))
        S=csr_matrix(A)
        cross=S.T@Y
        gram=(S.T@S).toarray(order='C')
        for j in range(len(D)):
            if gram[j,j]<1.e-10:continue
            u=D[j]+(cross[j]-gram[j]@D)/gram[j,j]
            D[j]=u/max(1.,np.linalg.norm(u))
    return mu,D,history
def pack(X,eligible,mu,D):
    Y=unit_rows(X.astype(float)-mu)
    A=solve(Y,D)
    info=metrics(Y[eligible],D,A[eligible])
    ids=np.flatnonzero(~eligible)
    if len(ids):info['unseen']=metrics(Y[ids],D,A[ids])
    # Check first-order optimality on a fixed sample of corpus rows.
    idx=np.linspace(0,len(Y)-1,128,dtype=int)
    H=A[idx]; cor=(Y[idx]-H@D)@D.T
    err=np.where(H!=0,abs(cor-PENALTY*np.sign(H)),np.maximum(0.,abs(cor)-PENALTY))
    info['sample_max_KKT_error']=float(np.max(err))
    return A.astype('float32'),info
def partitions(n):
    split=np.empty(n,dtype=int)
    for g,ix in enumerate(np.array_split(np.random.default_rng(1612).permutation(n),FOLDS)):split[ix]=g
    return split
