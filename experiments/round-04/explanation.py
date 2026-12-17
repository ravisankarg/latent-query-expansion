"""Decompose the *existing* proposed swaps. Reproduce scores without any judgments.
Remove no features and never rerank. The terms add exactly to the original margin.
"""
from run import TEST,params,model,key,Gallery,ordering,np,ProcessPoolExecutor,Path,NAMES
from score4 import csvout

def block(ds):
    X=np.load('corpus/'+ds+'.npy')
    nf=3 if ds=='arguana' else 1
    models=[model(key(ds,f)) for f in range(nf)]
    engines=[Gallery(X,m) for m in models]
    ps=[params(key(ds,f)) for f in range(nf)]
    out=[]
    j=NAMES.index('Mask guarded')
    for kind in ['real','mask']:
        filename=ds if kind=='real' else ds+'_mask'
        with np.load('results/'+filename+'.npz') as f:
            ranked,pool,actions,bad=[f[t] for t in ['ids','pool','proposed','failed']]
        if kind=='real':
            with np.load('samples/'+ds+'.npz') as f:Q,omit=f['Q'],f['omit']
        else:
            with np.load('pairs/'+ds+'_0.npz') as f:Q=f['mask2']
            omit=np.full(len(Q),-1)
        for i,(q,skip) in enumerate(zip(Q,omit)):
            if not actions[i,j] or bad[i,j]:continue
            fold=0 if skip<0 else next(k for k,m in enumerate(models) if m['parts'][skip]==3)
            I,F,*_=engines[fold].extract(q,skip)
            assert np.array_equal(I,pool[i])
            w=ps[fold]['w_mask']
            add,drop,margin,s=ordering(F,w);a=add[0];b=drop[0]
            assert I[a] in ranked[i,j] and I[b] not in ranked[i,j]
            scale=F[:,1].astype(float).std()/(F@w).std()
            h=.5*scale*w*(F[a].astype(float)-F[b])
            terms=[.5*(float(F[a,1])-float(F[b,1])),sum(h[:4]),sum(h[4:7]),sum(h[7:12]),sum(h[12:])]
            assert abs(sum(terms)-margin[0])<1.e-7
            out.append(dict(dataset=ds,kind=kind,query_row=i,advantage=margin[0],DIFF=terms[0],
                 vector_scores=terms[1],density=terms[2],neighborhood=terms[3],sparse=terms[4],
                 neighbor_query_delta=F[a,7]-F[b,7],centered_delta=F[a,2]-F[b,2]))
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as ex:
        rows=[row for data in ex.map(block,TEST) for row in data]
    csvout('margin_terms.csv',rows)
