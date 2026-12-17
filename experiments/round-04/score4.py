"""Evaluate fixed, independently verified rankings. No ranker imports.

Run after audit.py from the benchmark root. Recall and precision are percentages.
Differences and their paired bootstrap intervals are in percentage points.
All counts and regression rates pool queries. Means weight corpora equally.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import csv, hashlib, json
import numpy as np
from scipy.stats import beta

TEST=('nfcorpus','scifact','arguana')
SETS=TEST+('nfcorpus_dev','scifact_train','nfcorpus_train')
GROUPS={s:[[s]] for s in SETS}
GROUPS['Test macro']=[[s] for s in TEST]
GROUPS['Stress macro']=[['nfcorpus_train','nfcorpus_dev'],['scifact_train']]
COMPARISONS=[('Mask guarded','Noise guarded'),('Mask guarded','Mask open')]
KS=(1,5,10,15)
DRAWS=20000

def require(condition,*info):
    if not condition:
        raise ValueError(*info)

def csvout(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def verify():
    receipts=json.loads(Path('predictions.json').read_text())
    audit=json.loads(Path('verification.json').read_text())
    require(set(receipts)==set(SETS) and audit['checked']==receipts,'Stale or missing verification')
    methods=None
    for ds in SETS:
        p=Path('results')/(ds+'.npz')
        with p.open('rb') as fh:
            require(hashlib.file_digest(fh,'sha256').hexdigest()==receipts[ds],ds,'Prediction checksum mismatch')
        with np.load(p,allow_pickle=False) as f:
            names=f['methods'].tolist()
            require(names[:3]==['MiniLM','Rocchio','DIFF'] and len(names)==len(set(names)),ds,'Invalid methods')
            if methods is None:
                methods=names
            require(methods==names and 'nominees' in f.files,ds,'Prediction schema mismatch')
    for x,y in COMPARISONS:
        require(x in methods and y in methods,'Missing comparison',x,y)
    return methods

def read(ds,methods,per):
    meta=json.loads(Path('eval/'+ds+'_ids.json').read_text())
    gold=json.loads(Path('eval/'+ds+'.json').read_text())
    did,qid=meta['did'],meta['qid']
    require(set(qid)==set(gold),ds,'Query mismatch')
    with np.load('results/'+ds+'.npz',allow_pickle=False) as f:
        ids,V,noms=f['ids'],f['vec'].astype(float),f['nominees']
    n,m=len(qid),len(methods)
    require(noms.shape==ids.shape==(n,m,15),ds,'Check nominee dimensions')
    require(np.issubdtype(noms.dtype,np.integer) and noms.min()>=-1 and noms.max()<len(did),ds,'Bad nominee row')
    # Normalize before comparing geometric displacement relative to DIFF.
    V/=np.linalg.norm(V,axis=2,keepdims=True)
    angles=np.rad2deg(np.arccos(np.clip(np.sum(V*V[:,2:3,:],axis=2),-1.,1.)))
    angles[:,2]=0
    # First ten columns: R, P, hit deltas, swaps, positives in/out, +/- recall, angle.
    # Next eight: counts and recall attribution. Last columns: possible gain and pool size per k.
    stats=np.zeros((n,m,18+2*len(KS)))
    ix={d:i for i,d in enumerate(did)}
    for i,q in enumerate(qid):
        rel={d for d,v in gold[q].items() if v>0}
        nt=len(rel)
        require(nt>0,ds,q,'No positives')
        # Denominator includes all known positives, even when absent from the gallery.
        good={ix[d] for d in rel if d in ix}
        M,B=set(ids[i,0]),set(ids[i,2])
        hm,hb=len(M&good),len(B&good)
        free=any(t not in good for t in ids[i,2,10:])
        skip=ix.get(q,-1)
        for j,name in enumerate(methods):
            row=set(ids[i,j])
            new=len(row&good);delta=new-hb
            added=row-B;removed=B-row
            plus=added&good;minus=removed&good
            parts=[len(plus&M),len(plus-M),len(minus&M),len(minus-M)]
            out=stats[i,j]
            out[:10]=[100*new/nt,100*new/15,delta,new-hm,len(added),len(plus),len(minus),
                      100*max(0,delta)/nt,100*min(0,delta)/nt,angles[i,j]]
            out[10:14]=parts
            out[14:18]=out[10:14]*(100./nt)
            nom=noms[i,j]
            pool=set(nom[nom>=0])
            require(not pool.intersection(B) and skip not in pool,ds,q,name,'Nominee inside DIFF or self')
            require(len(pool)==np.sum(nom>=0),ds,q,name,'Duplicate nomination')
            # Even on an oracle win the selector may replace only one item at ranks 11..15.
            first=next((k+1 for k,v in enumerate(nom) if v in good),0)
            for h,k in enumerate(KS):
                out[18+2*h]=100*int(free and 0<first<=k)/nt
                out[19+2*h]=np.sum(nom[:k]>=0)
            per.append(dict(dataset=ds,qid=q,method=name,positives=nt,hits=new,
                         R15_pct=out[0],P15_pct=out[1],delta_hits_DIFF=delta,delta_hits_MiniLM=new-hm,
                         changes=len(added),incoming_hits=len(plus),outgoing_hits=len(minus),angle_deg=out[9],
                         restored_MiniLM_hits=parts[0],new_to_both_hits=parts[1],lost_common_hits=parts[2],
                         lost_DIFF_only_hits=parts[3],nominee_count=len(pool),first_positive_nominee_rank=first,
                         free_tail_slot=int(free)))
    return stats

def ci(mats,j,k,rng):
    # Sampling counts of repeated difference pairs gives exactly the same resampling
    # distribution as drawing the paired query rows, at a smaller memory cost.
    draws=np.zeros((DRAWS,2))
    for mat in mats:
        delta=mat[:,j,:2]-mat[:,k,:2]
        vals,freq=np.unique(delta,axis=0,return_counts=True)
        if len(vals)==1:
            draws+=vals[0]
        else:
            for start in range(0,DRAWS,2000):
                weights=rng.multinomial(len(mat),freq/len(mat),size=2000)
                draws[start:start+2000]+=(weights@vals)/len(mat)
    return np.percentile(draws/len(mats),[2.5,97.5],axis=0).T.ravel()

def summarize(data,methods):
    rng=np.random.default_rng(41937)
    metrics=[]; attribution=[]; oracle=[]; paired=[]
    for sample,groups in GROUPS.items():
        mats=[np.concatenate([data[s] for s in g],axis=0) for g in groups]
        combined=np.concatenate(mats,axis=0);n=len(combined)
        mean=np.mean([m.mean(axis=0) for m in mats],axis=0)
        for j,name in enumerate(methods):
            a=combined[:,j]; avg=mean[j]
            dr,dp=avg[:2]-mean[2,:2]
            loR,hiR,loP,hiP=ci(mats,j,2,rng)
            wins=int((a[:,2]>0).sum());lost=int((a[:,2]<0).sum())
            lost_cos=int((a[:,3]<0).sum()); changed=a[:,4]>0
            bound=100*beta.ppf(.95,lost+1,n-lost) if lost<n else 100.
            require(np.isclose(avg[7]+avg[8],dr),sample,name,'Recall contributions do not add up')
            metrics.append(dict(sample=sample,method=name,n=n,R15_pct=avg[0],P15_pct=avg[1],
                         dR_pp=dr,relative_R_pct=100*dr/mean[2,0] if mean[2,0] else '',R_low95=loR,R_high95=hiR,
                         dP_pp=dp,P_low95=loP,P_high95=hiP,wins=wins,ties=n-wins-lost,losses=lost,
                         loss_pct=100*lost/n,upper95_loss_pct=bound,losses_vs_MiniLM=lost_cos,
                         loss_vs_MiniLM_pct=100*lost_cos/n,changed=int(changed.sum()),swaps=int(a[:,4].sum()),
                         hits_in=int(a[:,5].sum()),hits_out=int(a[:,6].sum()),positive_contribution_pp=avg[7],
                         negative_contribution_pp=avg[8],median_angle_changed=np.median(a[changed,9]) if changed.any() else 0.))
            c=a[:,10:14].sum(axis=0).astype(int);v=avg[14:18]
            net=v[0]+v[1]-v[2]-v[3]
            require(np.isclose(net,dr) and c[0]+c[1]==a[:,5].sum() and c[2]+c[3]==a[:,6].sum(),
                    sample,name,'Attribution accounting mismatch')
            attribution.append(dict(sample=sample,method=name,restored_MiniLM_hits=c[0],new_to_both_hits=c[1],
                               lost_common_hits=c[2],lost_DIFF_only_hits=c[3],restored_pp=v[0],new_pp=v[1],
                               lost_common_pp=v[2],lost_DIFF_only_pp=v[3],net_pp=net))
            for h,k in enumerate(KS):
                gain=avg[18+2*h];sizes=a[:,19+2*h]
                oracle.append(dict(sample=sample,method=name,k=k,ideal_R15_pct=mean[2,0]+gain,
                              ideal_dR_pp=gain,improvable_queries=int((a[:,18+2*h]>0).sum()),
                              mean_pool=sizes.mean(),queries_with_nominees=int((sizes>0).sum())))
            if sample.endswith('macro'):
                print(f'{sample:13} {name:21} R {avg[0]:.4f} P {avg[1]:.4f} dR {dr:+.4f} dP {dp:+.4f} '
                      f'W {wins:3} L {lost:3} vsOriginal {lost_cos:3} changed {int(changed.sum()):4}',flush=True)
        for x,y in COMPARISONS:
            j,k=methods.index(x),methods.index(y)
            dr,dp=mean[j,:2]-mean[k,:2]
            loR,hiR,loP,hiP=ci(mats,j,k,rng)
            delta=combined[:,j,2]-combined[:,k,2]
            paired.append(dict(sample=sample,treatment=x,reference=y,dR_pp=dr,R_low95=loR,R_high95=hiR,
                          dP_pp=dp,P_low95=loP,P_high95=hiP,wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                          ties=int((delta==0).sum())))
    csvout('metrics.csv',metrics)
    csvout('attribution.csv',attribution)
    csvout('oracle.csv',oracle)
    csvout('paired_controls.csv',paired)

if __name__=='__main__':
    methods=verify()
    per=[]
    data={ds:read(ds,methods,per) for ds in SETS}
    csvout('per_query.csv',per)
    summarize(data,methods)
