"""Retrieval with one frozen query and corpus. No judgments or global query cache."""
from dictionary import np,csr_matrix,unit_rows,solve,fit,pack,partitions,SEEDS
from baseline import top,unit,diff
from project import project

PAIR_NAMES=['Code cosine','Linear open','Linear guarded','Coverage open','Coverage guarded',
            'Random open','Random guarded','Coverage minimax','Joint support']
METHODS=['MiniLM','Rocchio','DIFF','Deficit vector']+PAIR_NAMES
NOMINATORS=['Code cosine','Linear','Coverage','Random','Minimax','Joint']
WEIGHT=.35
MARGIN=.010

def channel_data(A,mu,D):
    # Store atom by document, with signs separated because opposite
    # coefficients are opposing evidence. At inference only active rows
    # of the sparse matrix are visited.
    A=csr_matrix(A)
    norms=np.sqrt(A.multiply(A).sum(axis=1).A1)
    from scipy.sparse import vstack
    M=vstack([A.T.maximum(0),(-A.T).maximum(0)],format='csr')
    M.eliminate_zeros()
    return mu,D,D@D.T,M,norms

def encode_channels(state,q,B,omit):
    mu,D,G,M,norms=state
    dim=len(D)
    raw=unit_rows(q[None,:].astype(float)-mu)
    a=solve(raw,D,gram=G)[0]
    support=np.flatnonzero(a)
    qa=np.abs(a[support])
    codes=M[support+dim*(a[support]<0)]
    # Keep only positive document evidence on the signed query channels.
    n=len(norms)-int(omit>=0)
    m=codes.tocoo()
    use=m.col!=omit
    j=m.row[use]; rows=m.col[use]; val=m.data[use].astype(float)
    count=np.bincount(j,minlength=len(qa))
    avg=np.bincount(j,weights=val,minlength=len(qa))/np.maximum(count,1)
    # Require at least three supporting documents, cap log inverse frequency.
    w=qa*np.minimum(5.,np.log((n+1.)/(1.+count)))*(count>=3)
    w/=max(w.sum(),1.e-12)
    e=val/(val+avg[j])
    selected=codes[:,B].toarray().astype(float)
    selected=selected/(selected+np.maximum(avg[:,None],1e-10))
    t=selected.sum(1)
    def collect(x):
        return np.bincount(rows,weights=x,minlength=len(norms)).astype(float)
    linear=collect(w[j]*e)
    # For each possible leaver b, evaluate the exact difference in log
    # coverage after removing b. Normalize to a [0,1] marginal score.
    def gain(c):
        scale=1./(1.+np.maximum(c,0))
        norm=max(1.e-12,w@np.log1p(scale))
        return collect(w[j]*np.log1p(e*scale[j]))/norm
    cov=np.stack([gain(t-selected[:,b]) for b in range(10,15)])
    # Direct query update along the underrepresented signed directions.
    residual_weights=w/(1.+t)
    direct=(residual_weights*np.sign(a[support]))@D[support]
    direct/=max(1.e-12,np.linalg.norm(direct))
    full_q=np.r_[a,-a]
    # Dot product of signed codes includes opposing coefficients.
    cs=(full_q@M)/np.maximum(1.e-12,norms*np.linalg.norm(a))
    sample=[len(support),np.sum((t==0)&(count>=3)),w[t==0].sum(),1.-np.linalg.norm(raw[0]-a@D)**2]
    return linear,cov,direct,np.asarray(cs),sample

def rank(X,v,skip):
    s=X@v
    if skip>=0:s[skip]=-np.inf
    return top(s)

def propose(X,q,z,B,omit,learned,control):
    # Full corpus scoring. No initial cosine shortlist restricts an entrant.
    l,c,d,cs,stats=map(np.stack,zip(*[encode_channels(m,q,B,omit) for m in learned]))
    rnd=np.stack([encode_channels(m,q,B,omit)[1] for m in control]) if control else c
    score=X@z; tail=B[10:];r=np.arange(5)
    dz=score[None,:].astype(float)-score[tail,None].astype(float)
    def matrix(S):
        if S.ndim==2:S=np.broadcast_to(S[:,None,:],(2,5,len(X)))
        return dz[None]+WEIGHT*(S-S[:,r,tail][:,:,None])
    C=matrix(c); L=matrix(l); R=matrix(rnd); S=matrix(cs)
    for m in [C,L,R,S]:
        m[:,:,B]=-np.inf
        if omit>=0:m[:,:,omit]=-np.inf
    # Mean of two dictionaries, or the lower of the two predictions.
    # A gated rule uses the same pair as its matching ungated ablation.
    scores=[S.mean(0),L.mean(0),C.mean(0),R.mean(0),C.min(0),np.minimum(C.min(0),L.min(0))]
    best=[np.unravel_index(x.argmax(),x.shape) for x in scores]
    choices=[]
    def decision(index,gate=None,threshold=0.):
        b,a=best[index]
        adv=scores[index][b,a]
        ok=adv>threshold and (gate is None or gate[:,b,a].min()>.002)
        choices.append((a,tail[b],bool(ok),adv))
    decision(0)
    decision(1);decision(1,L,MARGIN)
    decision(2);decision(2,C,MARGIN)
    decision(3);decision(3,R,MARGIN)
    decision(4,threshold=MARGIN)
    decision(5,threshold=MARGIN)
    # A separate, unrestricted direct vector control does not project a set.
    v=d.mean(0);v-=z*(v@z)
    direct=unit((z+np.tan(np.deg2rad(5.))*v).astype('float32'))
    # For a label-only ceiling keep the top-30 outsiders under each policy,
    # optimizing the outgoing slot independently for each proposed entrant.
    nominations=np.stack([top(m.max(0),30) for m in scores])
    c0,c1=[m.max(0).argmax() for m in C]
    info=np.r_[stats.mean(0),int(c0==c1),int(best[2][1]==best[1][1]),int(best[2][1]==best[3][1])]
    return choices,direct,nominations,info

def retrieve(X,raw,omit,models,only_primary=False):
    q=unit(raw); o=rank(X,q,omit); F=X[o[:5]]; z=diff(q,F); B=rank(X,z,omit)
    choices,direct,noms,info=propose(X,q,z,B,omit,*models)
    cache={}
    def decision(t):
        a,b,fire,_=t
        if not fire:return B,z,False
        if (a,b) not in cache:
            goal=B.copy();goal[goal==b]=a
            v,ok,angle=project(X,z,goal,omit)
            if ok:
                found=rank(X,v,omit)
                assert set(found)==set(goal) and angle<=15.
                cache[a,b]=(found,v,False)
            else:cache[a,b]=(B,z,True)
        return cache[a,b]
    if only_primary:
        r,v,_=decision(choices[PAIR_NAMES.index('Coverage guarded')])
        return v,r
    pr=unit(q+.5*F.mean(0))
    seq=[(o,q,False),(rank(X,pr,omit),pr,False),(B,z,False),(rank(X,direct,omit),direct,False)]
    seq+=[decision(o) for o in choices]
    ids,V,failed=map(np.stack,zip(*seq))
    assert all(len(set(row))==15 and omit not in row for row in ids)
    return ids,V,failed,np.array(choices),noms,info

class Expander:
    """Prototype primary rule for a corpus with no benchmark self-ID to omit."""
    def __init__(self,docs):
        self.X=np.asarray(docs,dtype='float32',order='C')
        if self.X.ndim!=2 or len(self.X)<1200 or self.X.shape[1]!=384 or not np.allclose(np.linalg.norm(self.X,axis=1),1,atol=1.e-5):
            raise ValueError('Use a normalized document matrix with 384 columns and at least 1200 rows.')
        fitrows=partitions(len(self.X))!=0
        self.models=[]
        for seed in SEEDS:
            mu,D,_=fit(self.X,fitrows,seed)
            A,_=pack(self.X,fitrows,mu,D)
            self.models.append(channel_data(A,mu,D))
    def expand(self,q):
        raw=np.asarray(q,dtype='float32')
        if raw.shape!=(384,) or not np.isfinite(raw).all() or np.linalg.norm(raw)<1.e-12:
            raise ValueError('Expected one finite, nonzero vector of length 384.')
        return retrieve(self.X,raw,-1,(self.models,[]),True)
