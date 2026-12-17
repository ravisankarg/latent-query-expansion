"""Evaluate held-out recovery of one source per pseudoquery. No human judgments."""
from audit import np,json,Path,TEST,top15,ProcessPoolExecutor
from prepare import sha
from score4 import csvout
import csv
def evaluate(item):
    token,digest=item
    ds,kind=token.split('_')
    file='results/'+token+'.npz'
    assert sha(file)==digest
    with np.load(file) as d:
        ids,vec,methods,pool,proposed,failed=[d[k] for k in ['ids','vec','methods','pool','proposed','failed']]
    X=np.load(f'corpus/{ds}.npy')
    state='models/'+ds+'_0.npz';pairs='pairs/'+ds+'_0.npz'
    with np.load(state) as f:parts=f['parts'];groups=f['groups']
    with np.load(pairs) as f:
        y=f['s2'];raw=f[kind+'2'];fit=f['s0'];dev=f['s1']
    assert np.all(parts[y]==2) and not set(groups[y]).intersection(groups[fit]) and not set(groups[y]).intersection(groups[dev])
    assert len(set(y))==len(y) and np.allclose(np.linalg.norm(vec,axis=2),1.,atol=1e-5)
    seen=(ids==y[:,None,None]).any(axis=2)
    present=(pool==y[:,None]).any(1)
    baseline=seen[:,2]
    changed=np.any(np.sort(ids,axis=2)!=np.sort(ids[:,2:3],axis=2),axis=2)
    # Rescan every method using independent float32 matrix-vector retrieval.
    for i,(V,r) in enumerate(zip(vec,ids)):
        for v,row in zip(V,r):
            assert np.array_equal(top15(X@v),row),(token,i)
    rawcos=(raw*X[y]).sum(1)
    h=np.stack([seen,seen&~baseline[:,None],(~seen)&baseline[:,None],changed,failed,proposed>0],axis=-1)
    print(token,len(y),len(y)*len(methods),'scans checked',flush=True)
    return ds,kind,methods.tolist(),h,present,float(rawcos.mean())
def main():
    receipts=json.loads(Path('synthetic_predictions.json').read_text())
    assert len(receipts)==9
    with ProcessPoolExecutor(max_workers=4) as ex:
        data={(ds,k):(h,p,cos,ms) for ds,k,ms,h,p,cos in ex.map(evaluate,receipts.items())}
    rows=[];checks=[]
    rng=np.random.default_rng(831)
    for kind in ['mask','noise','shift']:
        for name,sets in [*((x,[x]) for x in TEST),('Macro',TEST)]:
            group=[data[x,kind][0] for x in sets]
            rates=np.mean([arr.mean(0) for arr in group],axis=0)*100
            counts=np.vstack(group).sum(0)
            total=sum(len(arr) for arr in group)
            names=data[sets[0],kind][3]
            for j,method in enumerate(names):
                changes=[]
                for h in group:
                    d=h[:,j,0].astype(float)-h[:,2,0]
                    p=np.array([(d<0).sum(),(d==0).sum(),(d>0).sum()])/len(d)
                    z=rng.multinomial(len(d),p,size=20000)
                    changes.append((z[:,2]-z[:,0])/len(d))
                lo,hi=np.percentile(100*np.mean(changes,axis=0),[2.5,97.5])
                hit,win,loss,ch,bad,attempt=counts[j]
                rows.append(dict(sample=name,corruption=kind,method=method,n=total,
                    source_hit15_pct=rates[j,0],dR_pp=rates[j,0]-rates[2,0],low95=lo,high95=hi,
                    wins=win,losses=loss,loss_pct=100*loss/total,changed=ch,projected_attempts=attempt,failed=bad,
                    in_candidates_pct=100*np.mean([data[x,kind][1].mean() for x in sets]),
                    source_cosine=np.mean([data[x,kind][2] for x in sets])))
            checks.append(dict(sample=name,corruption=kind,n=total,full_scans=total*len(names)))
    csvout('synthetic_metrics.csv',rows);csvout('synthetic_audit.csv',checks)
if __name__=='__main__':main()
