"""Independent dense scans of saved vectors and an optional metric recount."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np, csv, json, time
from predict import NAMES,METHODS,sha
def verify():
    audits=[]
    with open('ranking_rows.csv','w',newline='') as o:
        w=csv.writer(o)
        w.writerow(['sample','query_row','method']+[f'document_row_{k+1}' for k in range(15)])
        for ds in NAMES:
            f=np.load('samples/'+ds+'.npz')
            X,omit=f['X'],f['omit']
            g=np.load('output/'+ds+'.npz')
            vec,indices=g['vec'],g['ids']
            for i,(query,rank,skip) in enumerate(zip(vec,indices,omit)):
                for v,ids,name in zip(query,rank,METHODS):
                    s=X@v
                    if skip>=0:s[skip]=-np.inf
                    actual=np.argsort(-s,kind='stable')[:15]
                    assert np.array_equal(ids,actual),(ds,i,name,actual,ids)
                    w.writerow([ds,i,name]+ids.tolist())
            audits.append({'set':ds,'queries':len(vec),'methods':len(METHODS),'full_scans':len(vec)*len(METHODS)})
            print(audits[-1],flush=True)
    Path('verification.json').write_text(json.dumps(audits,indent=2))
if __name__=='__main__':verify()
