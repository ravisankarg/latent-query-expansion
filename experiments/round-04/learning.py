"""Listwise relative-source learning. Trains only on synthetic source provenance."""
from features import *
from bank import key,TASKS,ProcessPoolExecutor
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.linalg import solve as lin_solve
import time

def fit_list(F,ranks,size):
    ok=ranks>=0
    Y=ranks[ok]
    X=F[ok,:,:size].astype('float64')
    X-=X.mean(1,keepdims=True)
    scale=np.maximum(1.e-5,np.sqrt((X*X).mean((0,1))))
    X/=scale
    # Conditional source likelihood over each actually retrieved candidate set.
    n=len(X);idx=np.arange(n)
    flat=X.reshape(-1,size)
    def fg(w):
        logits=(flat@w).reshape(n,-1)
        norm=logsumexp(logits,axis=1)
        residual=np.exp(logits-norm[:,None])
        residual[idx,Y]-=1
        val=np.mean(norm-logits[idx,Y])+.005*(w@w)
        grad=(flat.T@residual.ravel())/n+.010*w
        return val,grad
    res=minimize(fg,np.zeros(size),method='L-BFGS-B',jac=True,
                 options={'maxiter':100,'ftol':1.e-10,'gtol':1.e-6})
    assert res.success,res.message
    return res.x/scale,dict(fit_sources_in_pool=n,total_training_queries=len(ok),
                      mean_penalized_NLL=float(res.fun),standardized_weights=dict(zip(COLUMNS,res.x.tolist())))
def ridge(X,Q,source):
    # Linear least squares denoiser with an identity prior.
    Q=Q.astype(float); Y=X[source].astype(float)
    g=Q.T@Q
    lam=np.trace(g)/len(g)
    return (np.eye(len(g))+lin_solve(g+lam*np.eye(len(g)),Q.T@(Y-Q),assume_a='pos')).astype('float32')
def relative(F,w):
    raw=F[...,:len(w)]@w
    z=F[...,1].astype(float)
    # Put learned scores on DIFF's within-list scale, retain equal anchor weight.
    adjusted=(raw-raw.mean(-1,keepdims=True))*np.maximum(z.std(-1,keepdims=True),1.e-7)/np.maximum(raw.std(-1,keepdims=True),1.e-7)
    return .5*(adjusted+z)
def calibrate(s,r):
    i=np.arange(len(r));a=15+s[:,15:].argmax(1);b=10+s[:,10:15].argmin(1)
    gap=s[i,a]-s[i,b]
    harmful=gap[r==b];allowed=int(.005*len(r))
    # Smallest observed threshold meeting the pre-projection 0.5% synthetic
    # loss budget, with a 0.010 minimum margin. Require strict exceedance.
    cut=max(.010,float(np.sort(harmful)[::-1][allowed])) if len(harmful)>allowed else .010
    wins=int(((a==r)&(gap>cut)).sum());loss=int(((b==r)&(gap>cut)).sum())
    assert loss<=allowed
    return cut,dict(n=len(r),allowed=allowed,loss=loss,wins=wins,changed=int((gap>cut).sum()),
                initial_hits=int(((r>=0)&(r<15)).sum()),threshold=cut)
def learn(t):
    ds,fold=t; name=key(ds,fold);X=np.load('corpus/'+ds+'.npy')
    paths=json.loads(Path('features.json').read_text())
    def get(split,family):
        p=f'features/{name}_{split}_{family}.npz'
        assert sha(p)==paths[p]
        with np.load(p) as f:return f['values'],f['rank']
    saved={};log={}
    for family in ['mask','noise']:
        train,r=get(0,family);dev,tgt=get(1,family)
        for variant in (['mask','dense'] if family=='mask' else ['noise']):
            w,stats=fit_list(train,r,DENSE if variant=='dense' else len(COLUMNS))
            s=relative(dev,w);tau,meta=calibrate(s,tgt)
            saved['w_'+variant]=w;saved['tau_'+variant]=tau
            log[variant]=dict(stats=stats,calibration=meta)
            print(name,variant,meta,flush=True)
        del train,r,dev,tgt
    with np.load('pairs/'+name+'.npz') as f: saved['ridge']=ridge(X,f['mask0'],f['s0'])
    path='models/'+name+'_learned.npz'
    np.savez(path,**saved)
    return name,dict(digest=sha(path),fit=log)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:out=dict(ex.map(learn,TASKS))
    Path('learned.json').write_text(json.dumps(out,indent=2))
