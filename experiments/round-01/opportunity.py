"""Post-hoc diagnostic only. No output from this script may feed ranking."""
from predict import NAMES,METHODS,sha
from probe import rules
import numpy as np, csv, json
from pathlib import Path

def read(ds):
    meta=json.loads(Path('eval/'+ds+'_ids.json').read_text())
    qrels=json.loads(Path('eval/'+ds+'.json').read_text())
    with np.load('output/'+ds+'.npz') as f: B=f['ids'][:,METHODS.index('DIFF')]
    with np.load('probes/'+ds+'.npz') as f:
        C,feasible,orders=f['challenger'],f['passed'],f['order']
        assert f['rules'].tolist()==rules
    T=[{d for d,y in qrels[q].items() if y>0} for q in meta['qid']]
    sizes=np.asarray([len(t) for t in T])
    def relevant(indices):
        return np.array([[meta['did'][j] in t for j in row] for row,t in zip(indices,T)])
    incumbent=relevant(B)
    outside=relevant(C)
    n=incumbent.sum(axis=1)
    free=~incumbent[:,10:].all(1)
    last=~incumbent[:,14]
    data={}
    def record(key,ok):
        hits=n+ok.astype(int)
        data[key]=np.column_stack([100*hits/sizes,100*hits/15,100*(hits-n)/sizes,ok])
    record(('DIFF',0),np.zeros(len(B),bool))
    record(('Any of last five slots',45),free&outside.any(1))
    record(('Rank 15 only without vector check',45),last&outside.any(1))
    for r,rule in enumerate(rules):
        # Each size is a diagnostic upper bound. The selector knows all
        # judgments and can always abstain, and so cannot lose judged hits.
        ordered=np.take_along_axis(outside&feasible,orders[:,r],axis=1)
        prefix=ordered.cumsum(axis=1)>0
        for k in range(1,46):record((rule,k),last&prefix[:,k-1])
    return data
if __name__=='__main__':
    receipt=json.loads(Path('probes.json').read_text())
    assert sha('probe.py')==receipt['probe.py']
    for ds in NAMES[:3]:assert sha('probes/'+ds+'.npz')==receipt[ds]
    dsdata={ds:read(ds) for ds in NAMES[:3]}
    with open('opportunities.csv','w',newline='') as file:
        w=csv.writer(file)
        w.writerow(['sample','pool_order_or_constraint','num_outsiders','oracle_R15_pct','oracle_P15_pct','oracle_dR_pp','improvable_queries'])
        for key in dsdata[NAMES[0]]:
            rows=[]
            for ds,methods in dsdata.items():
                values=methods[key]
                row=[*values[:,:3].mean(0),int(values[:,3].sum())]
                rows.append(row);w.writerow([ds,*key,*row])
            macro=[*np.mean(rows,axis=0)[:3],sum(r[3] for r in rows)]
            w.writerow(['Test macro',*key,*macro])
            if key[1] in (0,1,5,10,15,30,45):print(key,*macro)
