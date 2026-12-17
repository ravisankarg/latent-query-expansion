"""Four disjoint corpus views. No exposed query is part of the fitted samples.
If a BEIR self row is in one part, that whole part is excluded at inference.
"""
import numpy as np

def normalize(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)

def sparse(y):
    # Odd function makes ICA sign choices irrelevant.
    return np.sign(y)*np.maximum(np.abs(y)-1.,0.)

def rotate(Y,seed):
    """Fixed-budget symmetric FastICA iterations, log cosh contrast."""
    W=np.linalg.qr(np.random.default_rng(seed).normal(size=(Y.shape[1],Y.shape[1])))[0]
    for _ in range(24):
        G=np.tanh(Y@W)
        U=Y.T@G/len(Y)-W*(1.-(G*G).mean(0))[None,:]
        e,V=np.linalg.eigh(U.T@U)
        W=U@(V/np.sqrt(np.maximum(e,1e-16)))@V.T
    return W

def prepare(X):
    models=[]
    groups=np.empty(len(X),dtype=int)
    for f,ix in enumerate(np.array_split(np.random.default_rng(20261216).permutation(len(X)),4)):
        groups[ix]=f
        B=X[ix].astype(float); mu=B.mean(0); B-=mu
        lam,V=np.linalg.eigh(B.T@B/len(B))
        # Regularized covariance inverse metric (unscaled ridge = mean eigenvalue).
        A=(V/np.sqrt(1.+np.maximum(0.,lam)/lam.mean())).astype('float32')
        # Use 128 large-variance axes before the orthogonal rotation.
        P=V[:,-128:]/np.sqrt(np.maximum(lam[-128:],1e-10))
        R=(P@rotate(B@P,113+f)).astype('float32')
        mu=mu.astype('float32')
        Y=X-mu
        models.append((mu,A,normalize(Y@A),R,normalize(sparse(Y@R))))
    return groups,models

def score(X,q,z,ids,skip,state):
    groups,models=state
    cv=[];ica=[]
    for f,(mu,A,Y,R,S) in enumerate(models):
        if skip>=0 and f==groups[skip]:continue
        centered=q-mu
        cv.append(Y[ids]@normalize(centered@A))
        ica.append(S[ids]@normalize(sparse(centered@R)))
    cv=np.array(cv);ica=np.array(ica)
    # Penalize instability across disjoint estimates of the metric.
    stability=cv.mean(0)-.5*cv.std(0)
    # ICA scores can have high variance. Keep a larger weight on dense scores.
    base=X[ids]@z
    return .5*(base+stability),.75*base+.25*ica.mean(0)
