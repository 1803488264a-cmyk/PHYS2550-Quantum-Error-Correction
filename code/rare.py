"""Estimate rare logical errors by conditioning on the count of independent DEM mechanisms."""
from decoders import *
def estimate(d,p,rng,model,grid):
    dem=circuit_at(d,p).detector_error_model(decompose_errors=True).flattened()
    weights=[]; terms=[]
    for inst in dem:
        if inst.type!='error':
            continue
        bits=np.zeros(len(grid.indices)+1,dtype=bool)
        for target in inst.targets_copy():
            if target.is_relative_detector_id(): bits[target.val]^=True
            elif target.is_logical_observable_id(): bits[-1]^=True
        terms.append(bits); weights.append(inst.args_copy()[0])
    q=np.asarray(weights); terms=np.stack(terms)
    # Truncated Poisson-binomial count distribution; retained coefficients are exact.
    prob=np.zeros(22);prob[0]=1
    for v in q:
        prob[1:]=prob[1:]*(1-v)+prob[:-1]*v
        prob[0]*=1-v
    odds=q/(1-q)
    odds/=odds.sum()
    def wrong(a):
        logits=predict_logits(model,grid,torch.from_numpy(a[:,:-1].copy()))
        return (logits.numpy().ravel()>=0)!=a[:,-1]
    assert not wrong(np.zeros_like(terms[:1])).item()
    val=prob[1]*np.dot(odds,wrong(terms))
    var=0
    for k,pk in enumerate(prob[2:],2):
        if pk<1e-12: continue
        n=24000 if k in (2,3) else 4000
        total=0; used=0
        # A distinct k-tuple has probability proportional to the product of its odds.
        while used<n:
            ids=rng.choice(len(q),(min(3000,n-used),k),p=odds)
            ids.sort(axis=1)
            ids=ids[(np.diff(ids,axis=1)!=0).all(axis=1)]
            total+=wrong(np.logical_xor.reduce(terms[ids],axis=1)).sum()
            used+=len(ids)
        rate=total/n
        val+=pk*rate
        var+=pk**2*rate*(1-rate)/(n-1)
    tail=max(0.,1-prob.sum())+prob[2:][prob[2:]<1e-12].sum()
    assert tail<1e-9
    return dict(d=d,p=p,estimate=val,se=np.sqrt(var),omitted_mass=tail)

if __name__=='__main__':
    rows=[]
    for d in DISTANCES:
        grid=DetectorGrid(circuit_at(d,TRAIN_P))
        model=make_model(grid)
        model.load_state_dict(torch.load(f'models/cnn_d{d}.pt',weights_only=True))
        for j,p in enumerate([.000005,.000015,.00003,.00005,.000075,.0001,.0002,.0004,.001]):
            rows.append(estimate(d,p,np.random.default_rng(99000+100*d+j),model,grid))
        pd.DataFrame(rows).to_csv('data/rare.csv',index=False)
        print('low-noise sweep',d,flush=True)
