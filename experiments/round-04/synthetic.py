"""Synthetic supervision. No query bank, text, qrels or real queries are read."""
from bank import key,TASKS,sha,np,unit_rows,Path,ProcessPoolExecutor,json

def corrupted(X,A,D,mu,source,donors,groups,seed):
    rng=np.random.default_rng(seed)
    latent=A[source].astype(float)
    # Independent omissions of active components. Require at least two when
    # available. Reweight remaining components and drop reconstruction residual.
    keep=rng.uniform(.12,.45,(len(source),1))
    use=(latent!=0)&(rng.random(latent.shape)<keep)
    for i in np.flatnonzero(use.sum(1)<2):
        active=np.flatnonzero(latent[i])
        use[i,rng.permutation(active)[:2]]=True
    dropped=latent*use*rng.uniform(.6,1.4,latent.shape)
    direction=dropped@D
    empty=(np.linalg.norm(direction,axis=1)<1.e-10)
    if empty.any():raise ValueError('zero support source')
    signal=unit_rows(direction)
    # Distractor is a different training document, sampled without any real query.
    other=rng.choice(donors,len(source))
    bad=groups[other]==groups[source]
    while bad.any():
        other[bad]=rng.choice(donors,bad.sum())
        bad=groups[other]==groups[source]
    distractor=unit_rows(X[other].astype(float)-mu)
    noise=unit_rows(rng.standard_normal(signal.shape))
    perturbed=unit_rows(signal+rng.uniform(.05,.5,(len(source),1))*distractor+
                        rng.uniform(.10,.6,(len(source),1))*noise)
    length=np.linalg.norm(X[source]-mu,axis=1,keepdims=True)
    masked=unit_rows(mu* rng.uniform(.6,1.05,(len(source),1))+length*perturbed)
    # Controls rotate within each source's tangent space to the *same angle*.
    # The isotropic control has no information about which components survived.
    x=unit_rows(X[source].astype(float))
    cos=np.clip((masked*x).sum(1,keepdims=True),-1,1)
    def at_angle(v):
        tangent=unit_rows(v-x*(v*x).sum(1,keepdims=True))
        y=cos*x+np.sqrt(1-cos*cos)*tangent
        assert np.max(abs((y*x).sum(1,keepdims=True)-cos))<1e-7
        return y
    isotropic=at_angle(rng.standard_normal(signal.shape))
    shifted=at_angle(distractor+.35*unit_rows(rng.standard_normal(signal.shape)))
    return masked.astype('float32'),isotropic.astype('float32'),shifted.astype('float32'),cos.ravel(),use.sum(1)

def worker(t):
    ds,fold=t;name=key(ds,fold);X=np.load(f'corpus/{ds}.npy')
    bank=f'models/{name}.npz'
    assert sha(bank)==json.loads(Path('banks.json').read_text())[name]['sha']
    with np.load(bank) as f:A,D,mu,parts,groups=[f[k] for k in ['A0','D0','mu','parts','groups']]
    idx=np.concatenate((np.repeat(np.flatnonzero(parts==0),2),np.flatnonzero(parts==1),np.flatnonzero(parts==2)))
    assert all(len(set(parts[groups==g]))==1 for g in set(groups))
    target=parts[idx];tmp={};meta={}
    for k in range(3):
        s=idx[target==k]
        masked,iso,shift,cos,num=corrupted(X,A,D,mu,s,np.flatnonzero(parts==0),groups,115+fold*61+k)
        tmp['s'+str(k)]=s
        tmp['mask'+str(k)]=masked;tmp['noise'+str(k)]=iso
        if k==2:tmp['shift2']=shift
        meta[k]=dict(n=len(s),sources=len(set(s)),mean_cosine=float(cos.mean()),
                     kept=float(num.mean()),cosine_quartiles=np.percentile(cos,[25,50,75]).tolist())
    dest=f'pairs/{name}.npz'
    np.savez(dest,**tmp)
    return name,dict(digest=sha(dest),metadata=meta)
if __name__=='__main__':
    Path('pairs').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as ex:
        records=dict(ex.map(worker,TASKS))
    Path('corruption.json').write_text(json.dumps(records,indent=2))
    for name,d in records.items(): print(name,d['metadata'][0])
