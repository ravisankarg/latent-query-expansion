"""Single-vector rankers and controls. All policy inputs are numerical."""
from learning import *
from project import project
from scipy.special import softmax
NAMES=['MiniLM','Rocchio','DIFF','Ridge denoiser','Mask open','Mask guarded','Mask wide',
       'Dense guarded','Noise guarded','Agreement','Selective']
def checkpoint(name):
    stats=json.loads(Path('learned.json').read_text())[name]
    path='models/'+name+'_learned.npz'
    assert sha(path)==stats['digest']
    with np.load(path) as f:params={k:f[k] for k in f.files}
    return params
def ordering(F,w):
    s=relative(F,w)
    a=15+np.argsort(-s[15:],kind='stable')
    b=10+np.argsort(s[10:15],kind='stable')
    return a,b,s[a[:5]]-s[b],s
def confidence(F,w):
    # Confidence heuristic based on probability granted to a candidate outside
    # DIFF. It is calibrated with synthetic pairs only.
    logits=F@w
    p=softmax(logits,axis=-1)
    s=relative(F,w)
    a=15+np.argmax(s[...,15:],axis=-1);b=10+np.argmin(s[...,10:15],axis=-1)
    return (np.take_along_axis(p,a[...,None],axis=-1)-np.take_along_axis(p,b[...,None],axis=-1))[...,0]
def select_cutoff(name,params):
    path=f'features/{name}_1_mask.npz'
    assert sha(path)==json.loads(Path('features.json').read_text())[path]
    with np.load(path) as f:dev=f['values']
    c=confidence(dev,params['w_mask'])
    return float(max(0.,np.quantile(c,.9)))
def rank(X,v,skip=-1):
    d=X@v
    if skip>=0:d[skip]=-np.inf
    return first(d,15)
def plans(F,p):
    mask,dense,noise=[ordering(F,p['w_'+k]) for k in ['mask','dense','noise']]
    a,b,g,s=mask
    active=int(g[0]>p['tau_mask'])
    # Maximize the smallest of the three margins for each exact incoming/outgoing pair.
    diff=np.stack([u[3][15:,None]-u[3][10:15][None,:] for u in [mask,dense,noise]])
    lower=diff.min(0)
    order=15+np.argsort(-lower.max(1),kind='stable')
    drop=10+lower[order[0]-15].argmax()
    adv=lower.max()
    return [(a,b,int(g[0]>0)),(a,b,active),(a,b,int((g[:3]>0).sum())),
            (dense[0],dense[1],int(dense[2][0]>p['tau_dense'])),
            (noise[0],noise[1],int(noise[2][0]>p['tau_noise'])),
            (order,np.asarray([drop]),int(adv>.010)),
            (a,b,int(active and confidence(F,p['w_mask'])>p['select_cutoff']))]
def apply_plan(X,z,I,skip,action,cache):
    a,b,count=action
    if not count:return I[:15],z,0
    token=tuple(sorted(zip(I[a[:count]],I[b[:count]])))
    if token in cache:return cache[token]
    target=I[:15].copy();target[b[:count]]=I[a[:count]]
    v,ok,angle=project(X,z,target,skip)
    if ok:
        selected=rank(X,v,skip)
        assert set(selected)==set(target) and angle<=15. and set(I[:10])<=set(selected)
        cache[token]=(selected,v,0)
    else:cache[token]=(I[:15],z,1)
    return cache[token]
def predict(gallery,raw,skip,p):
    X=gallery.X
    I,F,q,z,original=gallery.extract(raw,skip)
    roc=unit(q+.5*X[original[:5]].mean(0))
    den=unit(z+unit(q@p['ridge']))
    base=[(original,q,0),(rank(X,roc,skip),roc,0),(I[:15],z,0),(rank(X,den,skip),den,0)]
    actions=plans(F,p);cache={}
    out=base+[apply_plan(X,z,I,skip,a,cache) for a in actions]
    ids,vec,bad=map(np.stack,zip(*out))
    nom=np.full((len(NAMES),15),-1,dtype='int32')
    for j,(a,b,num) in enumerate(actions,4):nom[j]=I[a[:15]]
    proposed=np.array([0]*4+[a[2] for a in actions],dtype='int8')
    return ids.astype('int32'),vec,nom,proposed,bad.astype('int8'),I.astype('int32')
