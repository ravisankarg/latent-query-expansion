"""After ranking, count improvements a hypothetical perfect choice would allow."""
from predict import sha,TEST
from pathlib import Path
import csv,numpy as np,json
if __name__=='__main__':
    receipt=json.loads(Path('probes.json').read_text())
    assert all(sha('probes/'+ds+'.npz')==receipt[ds] for ds in TEST)
    tables=[]
    for ds in TEST:
        with np.load('results/'+ds+'.npz') as f:pool=f['pool']
        with np.load('probes/'+ds+'.npz') as f:short,valid=f['shortlist'],f['valid']
        assert not (valid&~short).any()
        ids=json.loads(Path('eval/'+ds+'_ids.json').read_text())
        labels=json.loads(Path('eval/'+ds+'.json').read_text())
        rows=[]
        for i,(p,q) in enumerate(zip(pool,ids['qid'])):
            rel={t for t,y in labels[q].items() if y>0}
            a=np.array([ids['did'][j] in rel for j in p])
            possible=(a[15:]&short[i]).any()
            win15=possible and not a[14]
            verified=(a[15:]&valid[i]).any() and not a[14]
            wins=[possible and not a[10:15].all(),win15,verified]
            rows.append([short[i].sum(),valid[i].sum(),*wins,*[v*100/len(rel) for v in wins]])
        tables.append([*np.sum(rows,axis=0)[:5],*np.mean(rows,axis=0)[5:]])
    macro=[*np.sum(tables,axis=0)[:5],*np.mean(tables,axis=0)[5:]]
    with open('probe_summary.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('dataset attempts valid improvable_last5 improvable_last1 improvable_verified ideal_dR_last5 ideal_dR_last1 ideal_dR_verified'.split())
        for ds,row in zip(TEST+['Test macro'],tables+[macro]):
            w.writerow([ds,*map(int,row[:5]),*row[5:]])
