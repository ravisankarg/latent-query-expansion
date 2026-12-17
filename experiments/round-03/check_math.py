"""Independent dense-array and closed-form checks. No benchmark labels."""
from expand import *
from dictionary import PENALTY,build
from pathlib import Path
if not Path('liblasso.so').exists():build()
rng=np.random.default_rng(49862)
def unit_tests():
    Y=unit_rows(rng.standard_normal((20,32)))
    D=np.eye(32)
    solution=solve(Y,D)
    assert np.allclose(solution,np.sign(Y)*np.maximum(abs(Y)-PENALTY,0.),atol=1.e-6)
    print('Identity dictionary matched closed-form soft thresholding.')
    # Dense, slow implementation of the exact marginal coverage calculation.
    W=unit_rows(rng.standard_normal((800,48))); u=W[0]; A=unit_rows(rng.normal(size=(96,48)))
    H=solve(W[1:],A)
    q=solve(u[None],A)[0]
    m=channel_data(H,np.zeros(48),A)
    omit=1; B=np.arange(12,27); use=np.arange(len(H))!=omit
    l,c,d,cs,info=encode_channels(m,u,B,omit)
    sd=np.maximum(0,H*np.sign(q))
    count=(sd[use]>0).sum(0)
    avg=sd[use].sum(0)/np.maximum(1,count)
    w=abs(q)*np.minimum(5,np.log((use.sum()+1)/(count+1)))*(count>=3)
    w=w/w.sum()
    R=sd/np.maximum(sd+avg,1e-12)
    U=lambda S:w@np.log1p(R[S].sum(0))
    assert np.allclose(l[use],(R@w)[use],atol=1.e-7)
    assert np.allclose(cs,unit_rows(H)@unit(q),atol=1e-7)
    for j,b in enumerate(B[10:]):
        rest=B[B!=b]
        norm=w@np.log1p(1./(1.+R[rest].sum(0)))
        for a in range(100,140):
            goal=B.copy();goal[goal==b]=a
            assert abs((U(goal)-U(B))/norm-(c[j,a]-c[j,b]))<1.e-8
    print('All 200 log-coverage differences and the linear and cosine scores matched direct dense calculations.')
    # Perturb a single excluded row. Its code must not affect eligible scores.
    H[omit]=10*rng.normal(size=len(q))
    L,C,D,CS,I=encode_channels(channel_data(H,np.zeros(48),A),u,B,omit)
    for x,y in [(l[use],L[use]),(c[:,use],C[:,use]),(cs[use],CS[use]),(d,D),(info,I)]:
        assert np.allclose(x,y,atol=1e-10)
    print('Changing the excluded row did not change any eligible score.')
if __name__=='__main__':unit_tests()
