"""Corpus-conditioned one-vector rule. No training queries or semantic labels."""
import numpy as np
from baseline import top,unit

def prepare(X):
    # Divide by number of coordinates, use a fixed regularizer in scatter units.
    # Corpus scatter and prior strengths are fitted before any query arrives.
    n,p=X.shape
    mean=X.mean(axis=0,dtype=np.float64)
    A=X.astype('float64')-mean
    C=A.T@A
    C.flat[::p+1]+=2*np.trace(C)/p
    return mean,np.linalg.inv(C),n

def rank(X,q,z,idx,state,excluded=None):
    """Compute a gradient of a Gaussian same-factor likelihood ratio at the local
    corpus centroid. The time-limited update is checked with an exact rescan."""
    mu,P,n=state
    if excluded is not None:
        # Remove the identical-ID row from statistics, retaining fixed ridge strength.
        r=excluded-mu; mu=mu-r/(n-1)
        h=P@r; P=P+np.outer(h,h)/((n-1)/n-r@h)
    s=X@z
    nearby=X[top(s,45)[5:45]].mean(0)
    # Shared Gaussian factor with correlation rho=0.5.
    # Two directions anchored on the original and the DIFF-refined query.
    Y=np.stack([q,z],axis=1).astype('float64')
    V=P@(Y-mu[:,None]-.5*(nearby-mu)[:,None])
    V/=np.maximum(1e-12,np.linalg.norm(V,axis=0))
    vwide=unit(V.mean(1).astype('float32'))
    free=(top(X@vwide),vwide)
    orig=(idx,z)
    V-=np.outer(z,z@V)
    V/=np.maximum(1.e-12,np.linalg.norm(V,axis=0))
    if V[:,0]@V[:,1]<0.:return orig,free
    cap=np.tan(np.deg2rad(6.))
    # The mean trajectory passes through the first top-15 membership change.
    moves=(X@V.astype('float32')).astype('float64')
    slope=moves.mean(1)
    out=np.ones(len(X),bool);out[idx]=False
    alt=np.flatnonzero(out&(s+cap*slope > (s[idx]+cap*slope[idx]).min()))
    if not len(alt):return orig,free
    gains=slope[alt,None]-slope[idx][None,:]
    gaps=s[idx][None,:]-s[alt,None]
    times=np.full(gains.shape,np.inf)
    np.divide(gaps,gains,out=times,where=gains>1e-9)
    j,i=np.unravel_index(times.argmin(),times.shape)
    if i<10 or not 0<times[j,i]<cap:return orig,free
    entrant,leaver=alt[j],idx[i]
    advantages=cap*(moves[entrant]-moves[leaver])-gaps[j,i]
    if advantages.min()<.005:return orig,free
    t=min(cap,times[j,i]+1.e-5/gains[j,i])
    updated=unit((z+t*V.mean(1)).astype('float32'))
    end=top(X@updated)
    if set(end)-set(idx)!={entrant} or set(idx)-set(end)!={leaver}:return orig,free
    return (end,updated),free
