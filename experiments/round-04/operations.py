"""Exposure, fallback rates and synthetic split counts. No judgments."""
from run import real,SETS,TEST
from policy import *
from score4 import csvout,GROUPS
def main():
    data={}; rows=[]; splits=[]
    for ds in SETS:
        with np.load('results/'+ds+'.npz') as f:
            prop=f['proposed'];bad=f['failed'];r=f['ids']
            counts=np.sum(~(r[:,:,None,:]==r[:,2,None,:,None]).any(2),axis=2)
            assert np.all(counts[:,4:]==(prop*(1-bad))[:,4:])
            assert np.all((r[:,4:,None,:]==r[:,2,None,:10,None]).any(3))
            data[ds]=np.stack((prop,bad,counts),axis=2)
    for sample,lists in GROUPS.items():
        m=np.vstack([data[d] for ls in lists for d in ls])
        for j,name in enumerate(NAMES):
            a,b,c=m[:,j,:].T
            rows.append(dict(sample=sample,method=name,n=len(m),proposed=int((a>0).sum()),swaps_proposed=int(a.sum()),
                             failed=int(b.sum()),changed=int((c>0).sum()),swaps=int(c.sum())))
    csvout('operations.csv',rows)
    for ds,f in TASKS:
        name=key(ds,f)
        with np.load('models/'+name+'.npz') as m:
            parts=m['parts'];groups=m['groups']
        with np.load('pairs/'+name+'.npz') as v:
            X=np.load('corpus/'+ds+'.npy')
            for i,tag in enumerate(['training','calibration','test']):
                src=v['s'+str(i)]
                mask=v['mask'+str(i)];noise=v['noise'+str(i)]
                err=np.max(np.abs(np.sum((mask-noise)*X[src],axis=1)))
                assert np.all(parts[src]==i) and err<1e-5
                splits.append(dict(corpus=ds,fold=f,split=tag,unique_source_rows=len(np.unique(src)),
                                   near_duplicate_groups=len(np.unique(groups[src])),pairs_per_family=len(src),
                                   maximum_cosine_difference=err))
    csvout('source_splits.csv',splits)
if __name__=='__main__':main()
