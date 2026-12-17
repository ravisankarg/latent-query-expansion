"""Evaluation-only attribution from saved rankings. No reranking, fitting or text."""
from audit import TEST,SETS,np,json,Path
from score4 import csvout

def rows(ds,family):
    art=family!='real'
    suffix='_'+family if art else ''
    with np.load('results/'+ds+suffix+'.npz') as f:
        M=f['methods'].tolist();A=f['ids'];P=f['pool'];N=f['nominees']
    if art:
        with np.load('pairs/'+ds+'_0.npz') as f:pos=[{i} for i in f['s2']]
    else:
        meta=json.loads(Path('eval/'+ds+'_ids.json').read_text())
        qrels=json.loads(Path('eval/'+ds+'.json').read_text())
        ix={s:j for j,s in enumerate(meta['did'])}
        pos=[{ix[d] for d,y in qrels[q].items() if y>0 and d in ix} for q in meta['qid']]
    k=M.index('Mask guarded');expected=[]
    for i,T in enumerate(pos):
        B=set(A[i,2]);C=set(A[i,0]);S=set(A[i,k])
        inc=S-B;out=B-S;pool=set(P[i])-B
        if inc:assert len(inc)==1 and len(out)==1
        h=len(T&S)-len(T&B);n=max(1,len(T))
        tail=set(A[i,2,10:])
        opportunity=bool((T&pool) and (tail-T))
        risk=bool(T&tail)
        expected.append(dict(n=1,single=int(len(T)==1),changed=int(bool(inc)),
          wins=int(h>0),losses=int(h<0),new_hits=len(inc&T-C),restored=len(inc&T&C),
          lost_common=len(out&T&C),lost_DIFF_only=len(out&T-C),
          put_new=100*len((inc&T)-C)/n,put_back=100*len(inc&T&C)/n,
          remove=100*len(out&T)/n,
          at_risk=int(risk),opportunity=int(opportunity),
          nominated_hit=int(bool(N[i,k,0] in T and (tail-T))),
          ideal_gain=100*opportunity/n))
    return expected

def aggregate(name,family,tables):
    rr=[r for ds in tables for r in ds];summed={k:sum(row[k] for row in rr) for k in rr[0]}
    for k in ['put_new','put_back','remove','ideal_gain']:
        summed[k]=np.mean([np.mean([r[k] for r in ds]) for ds in tables])
    for num,den,f in [('losses','at_risk','harm_when_at_risk_pct'),('wins','opportunity','realized_win_pct')]:
        summed[f]=100*summed[num]/summed[den] if summed[den] else ''
    return dict(sample=name,corruption=family,**summed)
if __name__=='__main__':
    stats=[]
    for fam in ['mask','noise','shift','real']:
        data={ds:rows(ds,fam) for ds in (SETS if fam=='real' else TEST)}
        for ds,t in data.items():stats.append(aggregate(ds,fam,[t]))
        stats.append(aggregate('Test macro',fam,[data[s] for s in TEST]))
        if fam=='real':
            stats.append(aggregate('Single-positive real',fam,[[r for r in data[s] if r['single']] for s in TEST]))
            stats.append(aggregate('Stress macro',fam,[data['nfcorpus_train']+data['nfcorpus_dev'],data['scifact_train']]))
    csvout('transfer.csv',stats)
