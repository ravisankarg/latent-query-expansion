"""Label-only evaluation. Verify every output digest before reading the judgments."""
from predict import sha, NAMES, METHODS
from pathlib import Path
import numpy as np
import json, csv
from scipy.stats import beta

anchor=METHODS.index('DIFF')
PRE=['MiniLM','DIFF']
defs=[('Union of DIFF and guarded variants',[2,3,5,6]),('Union of DIFF, guarded and open',[2,3,4,5,6]),('Union of all seven',[0,1,2,3,4,5,6])]
rng=np.random.default_rng(20261216)
def evaluate(ds,per,upper):
    src=Path('eval')
    ids=json.loads((src/(ds+'_ids.json')).read_text())
    qids,dids=ids['qid'],ids['did']
    gold=json.loads((src/(ds+'.json')).read_text())
    assert set(gold)==set(qids)
    ref=src/(ds+'_previous.csv')
    prev={}
    if ref.exists():
        with ref.open() as f:
            for q,k,*r in list(csv.reader(f))[1:]:
                prev[(q,{'DIFF5':'DIFF','Cosine':'MiniLM'}[k])]=r
    with np.load('output/'+ds+'.npz') as f:
        indices=f['ids']; V=f['vec']
        assert f['names'].tolist()==METHODS
    n=len(qids); L=len(METHODS)
    mat=np.zeros((n,L,8))
    oracle=np.zeros((n,len(defs),5))
    for i,q in enumerate(qids):
        T={d for d,y in gold[q].items() if y>0}
        npos=len(T)
        assert npos>0
        lists=[[dids[int(j)] for j in ids] for ids in indices[i]]
        if prev:
            for m in PRE: assert lists[METHODS.index(m)]==prev[q,m],(ds,q,m)
        seta=[set(row) for row in lists]
        B=seta[anchor]
        for k,method in enumerate(METHODS):
            S=seta[k]
            assert len(S)==15 and q not in S
            h=len(S&T);hits=h-len(B&T); cosine=h-len(seta[0]&T)
            inside=len((S-B)&T);outside=len((B-S)&T)
            v,z=V[i,k].astype(float),V[i,anchor].astype(float)
            deg=np.rad2deg(np.arccos(np.clip(v@z/np.linalg.norm(v)/np.linalg.norm(z),-1,1)))
            mat[i,k]=[h/npos,h/15,hits,cosine,len(S-B),inside,outside,deg]
            per.writerow([ds,q,method,npos,h,h/npos,h/15,hits,cosine,len(S-B),inside,outside,round(deg,6)])
        for j,(label,which) in enumerate(defs):
            U=set().union(*(seta[k] for k in which))
            h=min(15,len(U&T));b=len(B&T)
            oracle[i,j]=[h/npos,h/15,(h-b)/npos,int(h>b),len(U)]
    return mat,oracle

def aggregate(name,mats,oracles,w,upper):
    combined=np.concatenate(mats)
    means=np.mean([a[:,:,:2].mean(0) for a in mats],axis=0)
    for k,method in enumerate(METHODS):
        b=combined[:,k]; n=len(b); z=b[:,2]; loss=int((z<0).sum());changed=b[:,4]>0
        d=100*(means[k]-means[anchor])
        paired=[]
        for a in mats:
            delta=a[:,k,:2]-a[:,anchor,:2]
            unique,freq=np.unique(delta,axis=0,return_counts=True)
            samp=rng.multinomial(len(a),freq/len(a),size=20000)
            paired.append((samp@unique)/len(a))
        l,u=np.percentile(100*np.mean(paired,axis=0),[2.5,97.5],axis=0)
        ub=beta.ppf(.95,loss+1,n-loss)
        row=[name,method,n,100*means[k,0],100*means[k,1],d[0],l[0],u[0],d[1],l[1],u[1],
             int((z>0).sum()),int((z==0).sum()),loss,100*loss/n,100*ub,int((b[:,3]<0).sum()),
             int(sum(changed)),int(sum(b[:,4])),int(sum(b[:,5])),int(sum(b[:,6])),np.median(b[changed,7]) if changed.any() else 0]
        w.writerow(row)
        print(f'{name:<18} {method:<16} R {row[3]:7.4f} P {row[4]:7.4f} dR {d[0]:+.4f} dP {d[1]:+.4f} W {row[11]} L {loss} vsCos {row[16]} changed {row[17]}')
    for j,(label,_) in enumerate(defs):
        a=np.mean([v[:,j].mean(0) for v in oracles],axis=0)
        upper.writerow([name,label,100*a[0],100*a[1],100*a[2],int(sum(sum(v[:,j,3]) for v in oracles)),a[4]])
if __name__=='__main__':
    for file,digest in json.loads(Path('locked.json').read_text()).items():
        assert sha(file)==digest, file
    receipts=json.loads(Path('predictions.json').read_text())
    for ds in NAMES:
        assert sha('output/'+ds+'.npz')==receipts[ds]
    print('Verified ranking files, settings, inputs and all six sets of predictions.')
    with open('metrics.csv','w',newline='') as s,open('per_query.csv','w',newline='') as p,open('ceilings.csv','w',newline='') as o:
        w,per,upper=csv.writer(s),csv.writer(p),csv.writer(o)
        w.writerow('sample method queries R15_pct P15_pct dR_pp dR_low95 dR_high95 dP_pp dP_low95 dP_high95 wins ties losses loss_pct loss_up95_pct losses_vs_cosine changed swaps positives_in positives_out changed_median_degrees'.split())
        per.writerow('sample query method relevant hits R15 P15 delta_hits_DIFF delta_hits_cosine swaps positives_in positives_out angle_deg'.split())
        upper.writerow('sample pool R15_pct P15_pct dR_pp recoverable_queries macro_mean_pool_size'.split())
        data={ds:evaluate(ds,per,upper) for ds in NAMES}
        for ds,(v,a) in data.items():aggregate(ds,[v],[a],w,upper)
        aggregate('Test macro',[data[ds][0] for ds in NAMES[:3]],[data[ds][1] for ds in NAMES[:3]],w,upper)
        stress=[np.concatenate([data['nfcorpus_train'][j],data['nfcorpus_dev'][j]]) for j in [0,1]]
        aggregate('Stress macro',[stress[0],data['scifact_train'][0]],[stress[1],data['scifact_train'][1]],w,upper)
