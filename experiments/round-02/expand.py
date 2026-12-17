"""Minimal inference entry point for running the two exploratory methods on your own data.

Construct once with a normalized document matrix. Each lookup takes just
one embedding, returns (single_vector, ranked_row_numbers) and needs no labels.
"""
import numpy as np
from baseline import diff,unit,top
import graph,axes
from project import project

class Expander:
    def __init__(self,documents,method='graph'):
        X=np.asarray(documents,dtype='float32',order='C')
        if X.ndim!=2 or X.shape[1]!=384 or len(X)<121:
            raise ValueError('Expected a matrix of at least 121 unit rows, each with 384 dimensions')
        if not np.allclose(np.linalg.norm(X,axis=1),1.,atol=1e-5):
            raise ValueError('Normalize each document vector before constructing the index')
        if method not in ['graph','split']: raise ValueError('Use graph or split')
        self.X=X; self.method=method
        if method=='split':
            if len(X)<1024: raise ValueError('Use at least 1024 vectors for the split prototype')
            # The shared preparation also computes the unused sparse components.
            self.state=axes.prepare(X)

    def expand(self,query,omit=-1):
        X=self.X
        q=np.asarray(query,dtype='float32')
        if q.shape!=(384,) or not np.all(np.isfinite(q)) or np.linalg.norm(q)<1e-12:
            raise ValueError('Expected one nonzero finite vector with 384 dimensions')
        if not (-1<=omit<len(X)):raise ValueError('Invalid row to omit')
        q=unit(q)
        def lookup(v,n):
            score=X@v
            if omit>=0:score[omit]=-np.inf
            return top(score,n)
        orig=lookup(q,120)
        z=diff(q,X[orig[:5]])
        b=lookup(z,15)
        pool=np.r_[b,orig[~np.isin(orig,b)][:105]]
        if self.method=='graph':s=graph.score(X,q,z,pool,omit,None)
        else:s=axes.score(X,q,z,pool,omit,self.state)[0]
        entrant=15+s[15:].argmax()
        leaver=10+s[10:15].argmin()
        if s[entrant]>s[leaver]:
            target=b.copy();target[leaver]=pool[entrant]
            v,ok,_=project(X,z,target,omit)
            if ok:
                found=lookup(v,15)
                if set(found)==set(target):return v,found
        return z,b
