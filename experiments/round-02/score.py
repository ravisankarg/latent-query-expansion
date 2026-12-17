"""Join judgments only after verification. No score feeds a ranker."""
from predict import sha,check,SETS,TEST,METHODS,VIEWS
import numpy as np
import csv,json
from pathlib import Path
from scipy.stats import beta

RULES=['Cosine order','DIFF order','SoftCentroid order']+VIEWS+['Consensus order']
KS=[1,2,5,10,15,30,45,105]
GROUPS={d:[[d]] for d in SETS}
GROUPS.update({'Test macro':[[d] for d in TEST],
               'Stress macro':[['nfcorpus_dev','nfcorpus_train'],['scifact_train']]})
def get(ds,w,rw):
    meta=json.loads(Path('eval/'+ds+'_ids.json').read_text())
    qrels=json.loads(Path('eval/'+ds+'.json').read_text())
    qid,did=meta['qid'],meta['did']
    assert set(qrels)==set(qid)
    with np.load('results/'+ds+'.npz') as f:
        ids,pool,s,pairs,fail,fire,vec=(f[k] for k in ['ids','pool','scores','pairs','failed','fire','vec'])
    count=len(ids); size=len(METHODS)
    assert s.shape==(count,len(RULES),120)
    measurements=np.zeros((count,size,14))
    ceiling={}
    def record(name,k,i,opportunity,weight,poolsize):
        arr=ceiling.setdefault((name,k),np.zeros((count,3)))
        arr[i]=[opportunity*weight,opportunity,poolsize]
    for i,q in enumerate(qid):
        rel={d for d,y in qrels[q].items() if y>0}
        n=len(rel); assert n>0
        ok=lambda x:int(x>=0 and did[x] in rel)
        old=ids[i,2];base=set(old); bottom=old[10:]; free=any(not ok(x) for x in bottom)
        h0=sum(map(ok,old));cos=sum(map(ok,ids[i,0]))
        for j,m in enumerate(METHODS):
            row=ids[i,j]; h=sum(map(ok,row)); k=j-4
            add=set(row)-base; drop=base-set(row)
            a,b=pairs[i,k] if k>=0 else (-1,-1)
            proposed=ok(a)-ok(b) if a>=0 else 0
            fired=fire[i,k] if k>=0 else 0
            failed=fail[i,k] if k>=0 else 0
            v=vec[i,j].astype(float); z=vec[i,2].astype(float)
            deg=np.rad2deg(np.arccos(np.clip((v@z)/np.linalg.norm(v)/np.linalg.norm(z),-1,1)))
            measurements[i,j]=[100*h/n,100*h/15,h-h0,h-cos,len(add),sum(map(ok,add)),sum(map(ok,drop)),
                                 proposed,fired,failed,int(ok(a) and free),deg,h,n]
            w.writerow([ds,q,m,n,h,h-h0,h-cos,len(add),sum(map(ok,add)),sum(map(ok,drop)),
                        int(a),int(b),proposed,fired,failed,round(deg,6)])
            rw.writerow([ds,q,m,*row])
        # Perfect choice of at most one replacement and ideal abstention. No
        # projection requirement. All gains are measured against the DIFF list.
        C=pool[i,15:]
        R=np.array(list(map(ok,C)),bool)
        orders=np.argsort(-s[i,:,15:],axis=1,kind='stable')
        for v,name in enumerate(RULES):
            hit=np.flatnonzero(R[orders[v]])
            first=(hit[0]+1) if len(hit) else 106
            for k in KS:record(name,k,i,int(free and first<=k),100/n,k)
        for name,start in [('Four scoring methods',3),('All eight orderings',0)]:
            for k in KS:
                union=np.unique(orders[start:7 if start==3 else 8,:k])
                record(name,k,i,int(free and R[union].any()),100/n,len(union))
        nominated=set(x for x,b in pairs[i] if x>=0)
        record('All proposed swap entrants',1,i,int(free and any(map(ok,nominated))),100/n,len(nominated))
        offered=set().union(*(set(row) for row in ids[i]))
        diff=min(15,sum(map(ok,offered)))-h0
        record('Any 15 from all final lists',0,i,diff,100/n,len(offered))
    return measurements,ceiling

def bootstrap(groups,j,rng):
    sims=[]
    for m in groups:
        pair=m[:,j,:2]-m[:,2,:2]
        d,counts=np.unique(pair,axis=0,return_counts=True)
        draws=rng.multinomial(len(m),counts/len(m),size=20000)
        sims.append(draws@d/len(m))
    return np.percentile(np.mean(sims,axis=0),[2.5,97.5],axis=0).T.ravel()
def summarize(data,w,uw):
    rng=np.random.default_rng(20261216)
    for group,dslist in GROUPS.items():
        mats=[np.concatenate([data[d][0] for d in ls]) for ls in dslist]
        M=np.concatenate(mats)
        pt=np.mean([a[:,:,:2].mean(0) for a in mats],axis=0)
        n=len(M)
        for j,m in enumerate(METHODS):
            b=M[:,j]
            dR,dP=pt[j]-pt[2]
            loR,hiR,loP,hiP=bootstrap(mats,j,rng)
            wins,loss,loss0=[int(v.sum()) for v in [b[:,2]>0,b[:,2]<0,b[:,3]<0]]
            changed=b[:,4]>0
            bound=100*beta.ppf(.95,loss+1,n-loss) if loss<n else 100
            line=[group,m,n,*pt[j],dR,loR,hiR,dP,loP,hiP,dR*100/pt[2,0],wins,n-wins-loss,loss,100*loss/n,bound,loss0,100*loss0/n,
                  changed.sum(),int(b[:,4].sum()),int(b[:,5].sum()),int(b[:,6].sum()),
                  int((b[:,7]>0).sum()),int((b[:,7]<0).sum()),int(b[:,8].sum()),int(b[:,9].sum()),int(b[:,10].sum()),
                  np.median(b[changed,11]) if changed.any() else 0.]
            w.writerow(line)
            if group.endswith('macro'):
                print(f'{group:13} {m:18} R {pt[j,0]:.4f} P {pt[j,1]:.4f} dR {dR:+.4f} dP {dP:+.4f} W {wins} L {loss} vsM {loss0} changes {changed.sum()}')
        for key in data[SETS[0]][1]:
            groups=[np.concatenate([data[d][1][key] for d in ls]) for ls in dslist]
            delta=np.mean([a[:,0].mean() for a in groups])
            mat=np.concatenate(groups)
            uw.writerow([group,*key,pt[2,0]+delta,delta,int((mat[:,1]>0).sum()),mat[:,2].mean()])
if __name__=='__main__':
    check()
    pred=json.loads(Path('predictions.json').read_text())
    assert json.loads(Path('verification.json').read_text())['checked']==pred
    assert all(sha('results/'+d+'.npz')==pred[d] for d in SETS)
    with open('per_query.csv','w',newline='') as per, open('rankings.csv','w',newline='') as ranks:
        w,rw=csv.writer(per),csv.writer(ranks)
        w.writerow('set qid method positives hits delta_DIFF delta_MiniLM swaps positives_in positives_out nominee_row leaver_row proposed_gain fired failed angle'.split())
        rw.writerow(['set','qid','method']+[f'row_{i+1}' for i in range(15)])
        data={ds:get(ds,w,rw) for ds in SETS}
    with open('metrics.csv','w',newline='') as mf,open('opportunity.csv','w',newline='') as uf:
        w,uw=csv.writer(mf),csv.writer(uf)
        w.writerow('sample method n R15_pct P15_pct dR_pp dR_low95 dR_high95 dP_pp dP_low95 dP_high95 relative_R_pct wins ties losses loss_pct upper95_loss_pct losses_MiniLM loss_MiniLM_pct changed swaps in_hits out_hits proposed_wins proposed_losses fired failed oracle_wins median_angle'.split())
        uw.writerow('sample source k ideal_R15_pct ideal_dR_pp improvable_queries mean_outsiders'.split())
        summarize(data,w,uw)
