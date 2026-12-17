"""One query at a time. No dependence on generator masks, source identity or other queries."""
from dictionary import np,solve,unit_rows
from baseline import top,unit,diff
from pathlib import Path
from prepare import sha
import json

COLUMNS=['query','diff','center','whiten','local5','local25','hub','neighbor_mean','neighbor_max',
         'seed_support','seed_second','residual','sparse_cos','signed_overlap','rarity','sparse_mass',
         'soft_support','joint_overlap','sparse_peak']
DENSE=12
WIDTH=100

def first(s,n):
    threshold=np.partition(s,len(s)-n)[-n]
    j=np.concatenate((np.flatnonzero(s>threshold),np.flatnonzero(s==threshold)[:n-np.sum(s>threshold)]))
    return j[np.argsort(-s[j],kind='stable')]

def model(name):
    path='models/'+name+'.npz'
    assert sha(path)==json.loads(Path('banks.json').read_text())[name]['sha']
    with np.load(path) as d:return {k:d[k] for k in ['parts','groups','mu','A1','D1']}

class Gallery:
    def __init__(self,X,state,include=None):
        # For synthetic training/validation, pass only the respective subgallery.
        if include is None:include=np.arange(len(X))
        self.X=X
        self.mu=state['mu']
        self.D=state['D1']
        self.G=self.D@self.D.T
        self.A=state['A1'][include]
        assert len(self.A)==len(X)
        train=state['parts'][include]==0
        a=self.A[train]
        self.anorm=np.maximum(1e-7,np.linalg.norm(self.A,axis=1))
        self.frequency=np.stack([(a>0).mean(0),(a<0).mean(0)])
        self.average=np.maximum(1.e-6,np.stack([np.maximum(a,0).mean(0),np.maximum(-a,0).mean(0)])/
                                np.maximum(1.e-6,self.frequency))
        # Estimate a regularized inverse scatter metric only on fit documents.
        Y=unit_rows(X.astype(float)-self.mu)
        self.Y=Y.astype('float32')
        M=Y[train].T@Y[train]
        lam,V=np.linalg.eigh(M)
        self.T=(V/np.sqrt(1+np.maximum(lam,0)/lam.mean())).astype('float32')
        self.W=unit_rows(self.Y@self.T)
        # Keep one spare neighbor in case of equal-ID exclusion.
        self.nbr=np.empty((len(X),26),dtype='int32')
        self.sim=np.empty((len(X),26),dtype='float32')
        for i in range(0,len(X),256):
            s=X[i:i+256]@X.T
            s[np.arange(len(s)),i+np.arange(len(s))]=-np.inf
            ind=np.argpartition(-s,26,axis=1)[:,:26]
            ind=np.take_along_axis(ind,np.argsort(-np.take_along_axis(s,ind,axis=1),axis=1,kind='stable'),axis=1)
            self.nbr[i:i+len(s)]=ind
            self.sim[i:i+len(s)]=np.take_along_axis(s,ind,axis=1)
        self.Z=(X@self.mu).astype('float32')
    def extract(self,raw,skip=-1):
        q=unit(raw);X=self.X
        ori=np.clip(X@q,-1,1)
        if skip>=0:ori[skip]=-np.inf
        orig=first(ori,WIDTH)
        z=diff(q,X[orig[:5]])
        dz=X@z
        if skip>=0:dz[skip]=-np.inf
        B=first(dz,15)
        y=unit((q-self.mu).astype('float32'))
        ws=self.W@unit(y@self.T)
        # Candidate membership uses dense scores only and always contains the
        # original cosine top 15. The source is never inserted artificially.
        mix=.45*ori+.25*dz+.30*ws
        c=first(mix,WIDTH)
        idx=np.r_[B,orig[:15][~np.isin(orig[:15],B)]]
        I=np.r_[idx,c[~np.isin(c,idx)[:len(c)]]][:WIDTH]
        assert len(np.unique(I))==WIDTH and skip not in I
        a=solve(y.astype(float)[None,:],self.D,gram=self.G)[0]
        active=np.flatnonzero(a)
        aa=np.abs(a[active]);sign=np.sign(a[active]);neg=(sign<0).astype(int)
        df=self.frequency[neg,active];avg=self.average[neg,active]
        U=self.A[I][:,active]*sign[None,:]
        positive=np.maximum(0.,U)
        e=positive/(positive+avg)
        w=aa*np.minimum(5.,-np.log(np.maximum(1.e-5,df)))
        w/=max(1.e-8,w.sum())
        overlap=e@w
        sc=(U@aa)/(self.anorm[I]*max(1.e-8,np.linalg.norm(a)))
        rarity=(e>0)@w
        peak=(e*w).max(1,initial=0.)
        soft=(self.Y[I]@self.D[active].T)*sign[None,:]
        # Neighbor responses relative to the incoming query, excluding self.
        nn=self.nbr[I];similar=self.sim[I]
        if skip>=0:
            m=nn!=skip;keep=m&(m.cumsum(1)<=25)
            nn=nn[keep].reshape(WIDTH,25);similar=similar[keep].reshape(WIDTH,25)
        else:nn=nn[:,:25];similar=similar[:,:25]
        local=ori[nn]
        # Remove query direction before assessing support from other initial hits.
        seeds=orig[:6]
        G=X[I]@X[seeds].T
        den=np.sqrt(np.maximum(1.e-8,1.-ori[I]**2)[:,None]*np.maximum(1.e-8,1.-ori[seeds]**2)[None,:])
        cos=np.clip((G-ori[I,None]*ori[seeds])/den,-1.,1.)
        cos[G>=.97]=0
        support=np.sort(cos,axis=1)
        feat=np.column_stack([ori[I],dz[I],self.Y[I]@y,ws[I],
             similar[:,:5].mean(1),similar.mean(1),self.Z[I],local.mean(1),local.max(1),
             support[:,-1],support[:,-2],support[:,-3:].mean(1),
             sc,overlap,rarity,self.anorm[I],soft@w,np.sqrt(np.maximum(0.,sc*overlap)),peak])
        assert np.isfinite(feat).all()
        return I,feat.astype('float32'),q,z,orig[:15]
