"""Compute retrieval, opportunity, and control statistics after auditing all results."""
from predict import METHODS,NOMINATORS,SETS,TEST,check,sha
from pathlib import Path
import json,numpy as np,csv
from scipy.stats import beta
GROUPS={d:[[d]] for d in SETS}
GROUPS['Test macro']=[[d] for d in TEST]
GROUPS['Stress macro']=[['nfcorpus_train','nfcorpus_dev'],['scifact_train']]
KS=(1,2,5,10,15,30)
def csvout(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def read(ds,per):
    meta=json.loads(Path('eval/'+ds+'_ids.json').read_text())
    lab=json.loads(Path('eval/'+ds+'.json').read_text())
    did,qid=meta['did'],meta['qid']; assert set(qid)==set(lab)
    with np.load('results/'+ds+'.npz') as f:
        assert f['methods'].tolist()==METHODS
        ids,V,failed,choices,noms,diag=[f[k] for k in ['ids','vec','failed','choices','nominees','diagnostics']]
    n=len(qid); stats=np.zeros((n,len(METHODS),14));op={}
    def record(label,k,i,gain,pool):
        v=op.setdefault((label,k),np.zeros((n,3)))
        v[i]=[gain,int(gain>0),pool]
    for i,q in enumerate(qid):
        true={t for t,y in lab[q].items() if y>0}
        nt=len(true);assert nt
        hit=lambda idx: int(idx>=0 and did[idx] in true)
        hits=lambda s:sum(map(hit,s))
        baseline=ids[i,2]; B=set(baseline); h=hits(B);h0=hits(ids[i,0])
        free=hits(baseline[10:])<5
        for j,m in enumerate(METHODS):
            row=ids[i,j]; present=set(row);assert len(present)==15
            new=hits(present); incoming=present-B; outgoing=B-present
            a,b,fire,adv=-1,-1,0,0.
            if j>=4:
                a,b,fire,adv=choices[i,j-4];a=int(a);b=int(b);fire=int(fire)
                assert a not in B and b in baseline[10:] and q!=did[a]
                if fire and not failed[i,j]:assert incoming=={a} and outgoing=={b}
                else:assert B==present
            delta=new-h;prop=hit(a)-hit(b)
            x=V[i,j].astype(float);z=V[i,2].astype(float)
            angle=float(np.rad2deg(np.arccos(np.clip(x@z/np.linalg.norm(x)/np.linalg.norm(z),-1,1))))
            if j>=4:assert angle<15.001
            if j==3:assert angle<5.001
            stats[i,j]=[100*new/nt,100*new/15,delta,new-h0,len(incoming),hits(incoming),
                        hits(outgoing),fire,int(failed[i,j]),prop,100*max(0,delta)/nt,
                        100*min(0,delta)/nt,angle,100*int(free and hit(a))/nt]
            per.append(dict(dataset=ds,qid=q,method=m,positives=nt,hits=new,R15_pct=100*new/nt,
                        P15_pct=100*new/15,delta_hits_DIFF=delta,delta_hits_MiniLM=new-h0,
                        changes=len(incoming),incoming_hits=hits(incoming),outgoing_hits=hits(outgoing),
                        proposed_row=a,proposed_drop=b,proposed_gain=prop,fire=fire,projection_failed=int(failed[i,j]),
                        advantage=adv,angle_deg=angle))
        for r,name in enumerate(NOMINATORS):
            prospects=noms[i,r]
            assert len(set(prospects))==30 and not B.intersection(prospects)
            assert q not in {did[x] for x in prospects}
            relevant=np.cumsum(list(map(hit,prospects)))
            for k in KS:record(name,k,i,100*int(free and relevant[k-1]>0)/nt,k)
        for source,indices in [('All learned', [0,1,2,4,5]),('With random',list(range(6)))]:
            for k in KS:
                pool=set(noms[i,indices,:k].ravel())
                record(source,k,i,100*int(free and hits(pool)>0)/nt,len(pool))
        pool=set(ids[i].ravel())
        record('Any 15 from final lists',0,i,100*(min(hits(pool),15)-h)/nt,len(pool))
    return stats,op,diag
def ci(data,j,base,rng):
    draws=[]
    for block in data:
        d=block[:,j,:2]-block[:,base,:2]
        values,counts=np.unique(d,axis=0,return_counts=True)
        if len(values)==1:draws.append(np.broadcast_to(values,(20000,2)));continue
        b=rng.multinomial(len(d),counts/len(d),size=20000)@values/len(d)
        draws.append(b)
    return np.percentile(np.mean(draws,axis=0),[2.5,97.5],axis=0).T.ravel()
def summarize(d):
    rng=np.random.default_rng(31937)
    M=[];A=[];C=[];D=[]
    for sample,partitions in GROUPS.items():
        mats=[np.concatenate([d[ds][0] for ds in part]) for part in partitions]
        comb=np.concatenate(mats);n=len(comb)
        avg=np.mean([x.mean(0) for x in mats],axis=0)
        dia=np.concatenate([d[ds][2] for part in partitions for ds in part])
        z=dia.mean(0)
        D.append(dict(sample=sample,n=n,query_active=z[0],active_uncovered=z[1],uncovered_weight_pct=100*z[2],
                      query_reconstruction_pct=100*z[3],seed_top1_agreement_pct=100*z[4],
                      same_as_linear_pct=100*z[5],same_as_random_pct=100*z[6]))
        for j,name in enumerate(METHODS):
            low,high,pl,pu=ci(mats,j,2,rng)
            delta,dp=avg[j,:2]-avg[2,:2];a=comb[:,j]
            count=lambda v:int(v.sum())
            loss=count(a[:,2]<0);wins=count(a[:,2]>0);cos=count(a[:,3]<0)
            changed=a[:,4]>0
            upper=100*beta.ppf(.95,loss+1,n-loss) if loss<n else 100.
            item=dict(sample=sample,method=name,n=n,R15_pct=avg[j,0],P15_pct=avg[j,1],
                      dR_pp=delta,relative_R_pct=100*delta/avg[2,0],R_low95=low,R_high95=high,
                      dP_pp=dp,P_low95=pl,P_high95=pu,wins=wins,ties=n-wins-loss,losses=loss,
                      loss_pct=100*loss/n,upper95_loss_pct=upper,losses_vs_MiniLM=cos,loss_vs_MiniLM_pct=100*cos/n,
                      changed=count(changed),swaps=count(a[:,4]),hits_in=count(a[:,5]),hits_out=count(a[:,6]),
                      positive_contribution_pp=avg[j,10],negative_contribution_pp=avg[j,11],fired=count(a[:,7]),
                      failed=count(a[:,8]),proposal_wins=count(a[:,9]>0),proposal_losses=count(a[:,9]<0),
                      ideal_single_nomination_dR_pp=avg[j,13],median_angle_changed=np.median(a[changed,12]) if changed.any() else 0.)
            M.append(item)
            if sample.endswith('macro'):
                print(f'{sample:13} {name:20} R {avg[j,0]:.4f} P {avg[j,1]:.4f} dR {delta:+.4f} dP {dp:+.4f} W {wins:3} L {loss:3} vsOriginal {cos:3} changed {count(changed):4}',flush=True)
        for x,y in [('Coverage guarded','Linear guarded'),('Coverage open','Linear open'),
                    ('Coverage guarded','Random guarded'),('Coverage open','Random open'),
                    ('Coverage guarded','Coverage open')]:
            j=METHODS.index(x);k=METHODS.index(y)
            low,high,pl,pu=ci(mats,j,k,rng)
            delta,dp=avg[j,:2]-avg[k,:2]
            diff=comb[:,j,2]-comb[:,k,2]
            C.append(dict(sample=sample,treatment=x,reference=y,dR_pp=delta,R_low95=low,R_high95=high,
                       dP_pp=dp,P_low95=pl,P_high95=pu,wins=count(diff>0),losses=count(diff<0),ties=count(diff==0)))
        for key in d[TEST[0]][1]:
            rows=[np.concatenate([d[ds][1][key] for ds in part]) for part in partitions]
            change=np.mean([a[:,0].mean() for a in rows])
            allrows=np.concatenate(rows)
            A.append(dict(sample=sample,policy=key[0],k=key[1],ideal_R15_pct=avg[2,0]+change,
                          ideal_dR_pp=change,improvable_queries=int(allrows[:,1].sum()),mean_pool=float(allrows[:,2].mean())))
    csvout('metrics.csv',M);csvout('paired_controls.csv',C);csvout('opportunities.csv',A);csvout('diagnostics.csv',D)
if __name__=='__main__':
    check()
    pred=json.loads(Path('predictions.json').read_text())
    assert json.loads(Path('verification.json').read_text())['checked']==pred
    assert all(sha('results/'+ds+'.npz')==pred[ds] for ds in SETS)
    per=[]
    d={ds:read(ds,per) for ds in SETS}
    csvout('per_query.csv',per);summarize(d)
