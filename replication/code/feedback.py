"""One-dimensional Gaussian score-function control driven by empirical detector events."""
from functools import lru_cache
import numpy as np
import pandas as pd
import stim,pymatching

BATCH, TRAIN_SHOTS, TEST_SHOTS, EPOCHS, RUNS=40,32,4000,80,12
SIG_MIN,SIG_MAX=.07,.35
@lru_cache(None)
def system(bin_id):
    c=stim.Circuit.generated('surface_code:rotated_memory_z',distance=5,rounds=5,
                             after_clifford_depolarization=bin_id*.00025)
    m=pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
    return c,m

class Device:
    def __init__(self,seed):
        self.samplers={}
        self.seed=seed
    def observe(self,u,target,n,evaluate=False):
        p=min(.03,.003+.012*(u-target)**2)
        key=int(np.rint(p/.00025))
        c,m=system(key)
        if key not in self.samplers:
            self.samplers[key]=c.compile_detector_sampler(seed=self.seed+key)
        a,b=self.samplers[key].sample(n,separate_observables=True)
        if evaluate:return a.mean(),int((m.decode_batch(a)!=b).sum())
        return a.mean()

def run(seed):
    # Signed target is visible to the simulator only.
    rng=np.random.default_rng(seed)
    target=.55*(np.arange(EPOCHS)>=15)+.36*np.sin(2*np.pi*np.arange(EPOCHS)/50+rng.uniform(0,2*np.pi))
    mu,logsd,rule=0.,np.log(.2),0.
    hardware=Device(100000*seed)
    rule_hw=Device(100000*seed+10000)
    evaluators={name:Device(100000*seed+20000+1000*j) for j,name in enumerate(['fixed','heuristic','rl_mean','rl_exploring'])}
    rows=[]
    for i,x in enumerate(target):
        sd=np.exp(logsd)
        for name,u in [('fixed',0.),('heuristic',rule),('rl_mean',mu),('rl_exploring',mu)]:
            if name=='rl_exploring':
                # Evaluate the full stochastic policy at the same total shot budget.
                vals=[evaluators[name].observe(mu+sd*z,x,TEST_SHOTS//20,True) for z in rng.normal(size=20)]
                edr=np.mean([v[0] for v in vals]);errors=sum(v[1] for v in vals)
            else:edr,errors=evaluators[name].observe(u,x,TEST_SHOTS,True)
            rows.append(dict(seed=seed,epoch=i,policy=name,mu=u,sigma=sd if name.startswith('rl') else 0,
                             edr=edr,errors=errors,shots=TEST_SHOTS))
        z=rng.normal(size=BATCH)
        reward=-np.array([hardware.observe(mu+sd*v,x,TRAIN_SHOTS) for v in z])
        advantage=reward-reward.mean()
        # On-policy Gaussian score step, with an entropy term on log standard deviation.
        mu+=np.clip(2*np.mean(advantage*z)/sd,-.09,.09)
        logsd=np.clip(logsd+8*(np.mean(advantage*(z*z-1))+.0005),np.log(SIG_MIN),np.log(SIG_MAX))
        up=rule_hw.observe(rule+.15,x,TRAIN_SHOTS*BATCH//2)
        down=rule_hw.observe(rule-.15,x,TRAIN_SHOTS*BATCH//2)
        rule+=.045*np.sign(down-up)
    return rows
if __name__=='__main__':
    rows=[]
    for seed in range(1,RUNS+1):
        rows.extend(run(seed))
    pd.DataFrame(rows).to_csv('replication/data/feedback.csv',index=False)
