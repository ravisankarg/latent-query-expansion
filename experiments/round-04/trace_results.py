"""Post-hoc analysis of preexisting swaps. Do not use to claim causal effects."""
from audit import np,json,Path,TEST
from score4 import csvout
import csv
def main():
    lookup={}
    for ds in TEST:
        for k in ['real','mask']:
            filename=ds+('' if k=='real' else '_mask')
            with np.load('results/'+filename+'.npz') as f:
                r=f['ids'];j=f['methods'].tolist().index('Mask guarded')
            if k=='mask':
                with np.load('pairs/'+ds+'_0.npz') as f:pos=[{v} for v in f['s2']]
            else:
                ids=json.loads(Path('eval/'+ds+'_ids.json').read_text())
                truth=json.loads(Path('eval/'+ds+'.json').read_text())
                ix={d:i for i,d in enumerate(ids['did'])}
                pos=[{ix[d] for d,y in truth[q].items() if y>0 and d in ix} for q in ids['qid']]
            for i,T in enumerate(pos):
                diff=len(set(r[i,j])&T)-len(set(r[i,2])&T)
                lookup[ds,k,i]=['tie','win','loss'][diff]
    terms=list(csv.DictReader(open('margin_terms.csv')))
    for r in terms:r['outcome']=lookup[r['dataset'],r['kind'],int(r['query_row'])]
    groups=[]
    for kind in ['mask','real']:
        for sample in ['Pooled',*TEST]:
            for outcome in ['all','win','loss','tie']:
                t=[r for r in terms if r['kind']==kind and (outcome=='all' or r['outcome']==outcome) and (sample=='Pooled' or sample==r['dataset'])]
                if not t:continue
                fields=['advantage','DIFF','vector_scores','density','neighborhood','sparse','neighbor_query_delta','centered_delta']
                pos=np.array([[float(r[x]) for x in fields] for r in t])
                groups.append(dict(sample=sample,kind=kind,outcome=outcome,n=len(t),**dict(zip(fields,pos.mean(0))),
                    lower_neighbor_pct=100*(pos[:,6]<0).mean(),neighborhood_largest_pct=100*(pos[:,1:6].argmax(1)==3).mean()))
    csvout('explanations.csv',groups)
if __name__=='__main__':main()
