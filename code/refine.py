"""Independent finer MWPM sweep and interpolation of adjacent-distance crossings."""
import numpy as np
import pandas as pd
import stim, pymatching

def crossing(x,delta,near):
    indices=np.flatnonzero((delta[:-1]<=0)&(delta[1:]>0))
    if not len(indices):
        return np.nan
    i=min(indices,key=lambda i:abs((x[i]+x[i+1])/2-near))
    return x[i]-delta[i]*(x[i+1]-x[i])/(delta[i+1]-delta[i])

if __name__=='__main__':
    rows=[]
    x=np.arange(65,111,2)*1e-4
    n=200_000
    for d in (3,5,7):
        for i,p in enumerate(x):
            c=stim.Circuit.generated('surface_code:rotated_memory_z',distance=d,rounds=d,after_clifford_depolarization=p)
            m=pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
            a,b=c.compile_detector_sampler(seed=88000+d*100+i).sample(n,separate_observables=True)
            k=np.count_nonzero(m.decode_batch(a)!=b)
            rows.append(dict(d=d,p=p,n=n,errors=k))
        print('refined',d,flush=True)
    table=pd.DataFrame(rows)
    table.to_csv('data/fine.csv',index=False)
    rates=table.pivot(index='p',columns='d',values='errors')/n
    rng=np.random.default_rng(5252)
    results=[]
    for a,b in [(3,5),(3,7),(5,7)]:
        diff=(rates[b]-rates[a]).values
        center=crossing(x,diff,.0088)
        draws=(rng.binomial(n,rates[b],(4000,len(x)))-rng.binomial(n,rates[a],(4000,len(x))))/n
        roots=np.array([crossing(x,row,center) for row in draws])
        lo,hi=np.nanquantile(roots,[.025,.975])
        results.append(dict(pair=f'{a}/{b}',p=center,lo=lo,hi=hi,valid=int(np.isfinite(roots).sum())))
    pd.DataFrame(results).to_csv('data/crossings.csv',index=False)
