"""Evaluate the two separate experiments after their predictions are frozen."""
import score
from predict import sha,check,SETS,TEST,METHODS
from popularity import LABELS as POP
from reconstruction import LABELS as REC
import numpy as np,csv,json
from pathlib import Path

def evaluate(ds,w,rw):
    meta=json.loads(Path('eval/'+ds+'_ids.json').read_text())
    gold=json.loads(Path('eval/'+ds+'.json').read_text())
    did,qid=meta['did'],meta['qid']
    with np.load('results/'+ds+'.npz') as f:
        ids=f['ids'][:,:3]; V=f['vec'][:,:3]
    with np.load('results/'+ds+'_pop.npz') as p, np.load('results/'+ds+'_rec.npz') as r:
        rows=np.concatenate((ids,p['ids'],r['ids']),axis=1)
        vec=np.concatenate((V,p['vec'],r['vec']),axis=1)
        n=len(rows)
        z=np.zeros((n,3),dtype=int)
        attempts=np.column_stack([z,p['fire'].astype(int),r['fire']])
        fail=np.column_stack([z,p['failed'][:,None]&p['fire'],r['failed']])
        add=np.column_stack([-1-z,np.tile(p['nom'][:,None],(1,3)),np.tile(r['nom'][:,:1],(1,2))])
        drop=np.column_stack([-1-z,np.tile(p['leave'][:,None],(1,3)),np.tile(r['leave'][:,:1],(1,2))])
        second=np.column_stack([-1-np.zeros((n,6),int),r['nom'][:,1],-1-z[:,0]])
        secdrop=np.column_stack([-1-np.zeros((n,6),int),r['leave'][:,1],-1-z[:,0]])
    m=np.zeros((n,len(score.METHODS),14))
    diag={name:np.zeros((n,3)) for name in [('Popularity',1),('Reconstruction',1),('Reconstruction',2)]}
    for i,q in enumerate(qid):
        rel={d for d,y in gold[q].items() if y>0}
        k=len(rel)
        pos=lambda t:int(t>=0 and did[t] in rel)
        hits=lambda s:sum(map(pos,s))
        base=set(rows[i,2]); old=hits(base);cos=hits(rows[i,0]);free=hits(rows[i,2,10:])<5
        z=vec[i,2].astype(float)
        for j,meth in enumerate(score.METHODS):
            row=rows[i,j];v=vec[i,j].astype(float)
            inc=set(row)-base;out=base-set(row);h=hits(row)
            a,b=add[i,j],drop[i,j]
            if j>=3:
                assert set(rows[i,2,:10])<=set(row)
                assert len(inc)==(attempts[i,j] if not fail[i,j] else 0)
            degree=np.rad2deg(np.arccos(np.clip(v@z/np.linalg.norm(z)/np.linalg.norm(v),-1.,1.)))
            pg=pos(a)-pos(b)
            if attempts[i,j]>1:pg+=pos(second[i,j])-pos(secdrop[i,j])
            m[i,j]=[100*h/k,100*h/15,h-old,h-cos,len(inc),hits(inc),hits(out),pg,
                    int(attempts[i,j]>0),fail[i,j],int(free and pos(a)),degree,h,k]
            w.writerow([ds,q,meth,k,h,h-old,h-cos,len(inc),hits(inc),hits(out),a,b,second[i,j],secdrop[i,j],
                        attempts[i,j],fail[i,j],round(degree,6)])
            rw.writerow([ds,q,meth,*row])
        for name,l in diag:
            cand=[add[i,3]] if name=='Popularity' else [add[i,6],second[i,6]][:l]
            possible=int(free and hits(cand)>0)
            diag[name,l][i]=[100*possible/k,possible,l]
    return m,diag
if __name__=='__main__':
    check()
    for kind,script in [('pop','popularity'),('rec','reconstruction')]:
        receipt=json.loads(Path(kind+'_predictions.json').read_text())
        assert sha(script+'.py')==Path(script+'.sha256').read_text().split()[0]
        assert all(sha('results/'+d+'_'+kind+'.npz')==receipt[d] for d in SETS)
    assert all(sha('results/'+d+'.npz')==h for d,h in json.loads(Path('predictions.json').read_text()).items())
    score.METHODS=METHODS[:3]+POP+REC
    with open('extra_per_query.csv','w',newline='') as f,open('extra_rankings.csv','w',newline='') as rr:
        w,rw=csv.writer(f),csv.writer(rr)
        w.writerow('set qid method positives hits delta_DIFF delta_MiniLM swaps positives_in positives_out entrant leaver second_entrant second_leaver num_attempted failed angle'.split())
        rw.writerow(['set','qid','method']+[f'row_{i+1}' for i in range(15)])
        data={ds:evaluate(ds,w,rw) for ds in SETS}
    with open('extra_metrics.csv','w',newline='') as mf,open('extra_opportunity.csv','w',newline='') as uf:
        w,uw=csv.writer(mf),csv.writer(uf)
        with open('metrics.csv') as f:w.writerow(next(csv.reader(f)))
        with open('opportunity.csv') as f:uw.writerow(next(csv.reader(f)))
        score.summarize(data,w,uw)
