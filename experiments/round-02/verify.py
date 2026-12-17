"""Verify predictions against exact scans in original row order and prior ranks."""
from predict import sha, check, SETS, TEST, METHODS
from pathlib import Path
import numpy as np
import json,csv
from concurrent.futures import ProcessPoolExecutor

def verify(ds):
    with np.load('samples/'+ds+'.npz') as f:
        X,Q,omit=f['X'],f['Q'],f['omit']
    with np.load('results/'+ds+'.npz') as f:
        v,rows,pool,site,bad,fire=f['vec'],f['ids'],f['pool'],f['pairs'],f['failed'],f['fire']
        assert f['methods'].tolist()==METHODS
    assert np.allclose(np.linalg.norm(v,axis=2),1.,atol=1e-5)
    assert v.shape==(len(Q),len(METHODS),384)
    for i,skip in enumerate(omit):
        for j,m in enumerate(METHODS):
            score=X@v[i,j]
            if skip>=0:score[skip]=-np.inf
            found=np.argsort(-score,kind='stable')[:15]
            assert np.array_equal(found,rows[i,j]),(ds,m,i)
            if j>=4:
                before=rows[i,2]
                assert set(before[:10])<=set(found) and len(set(found)-set(before))<=1
                k=j-4
                if fire[i,k] and not bad[i,k]:
                    a,b=site[i,k]
                    assert set(found)==(set(before)-{b})|{a}
                    assert a in pool[i,15:] and b in before[10:]
                    assert v[i,j]@v[i,2]>=np.cos(np.deg2rad(15.))-1.e-6
                else:assert np.array_equal(found,before)
    compared=0
    if ds in TEST:
        ids=json.loads(Path('eval/'+ds+'_ids.json').read_text())
        with open('eval/'+ds+'_previous.csv') as f:
            ref={(q,m):rest for q,m,*rest in list(csv.reader(f))[1:]}
        for i,q in enumerate(ids['qid']):
            for m,k in [('Cosine',0),('DIFF5',2)]:
                assert [ids['did'][int(x)] for x in rows[i,k]]==ref[q,m]
                compared+=1
    result=dict(dataset=ds,full_scans=len(v)*len(METHODS),queries=len(v),rankings_matched_prior=compared)
    print(result,flush=True)
    return result
if __name__=='__main__':
    check()
    pred=json.loads(Path('predictions.json').read_text())
    assert all(sha('results/'+d+'.npz')==pred[d] for d in SETS)
    with ProcessPoolExecutor(max_workers=3) as ex:
        rows=list(ex.map(verify,SETS))
    Path('verification.json').write_text(json.dumps({'checked':pred,'audit':rows},indent=2))
