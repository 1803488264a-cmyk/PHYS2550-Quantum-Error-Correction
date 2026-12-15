"""Simulate d=5 memory shots under the three controllers' held-out drift trajectories."""
import numpy as np
import pandas as pd
import stim, pymatching
from control import paths,hand,ACTIONS,EDGES,STEPS,noise
from scipy.stats import t

if __name__=='__main__':
    from control import rollout
    val=paths(778,256)
    band=min(np.arange(.05,.451,.025),key=lambda b:rollout(hand(b),val)[0].mean())
    q=np.load('models/drift_q.npy')
    policies=[('No action',lambda s: np.zeros_like(s)),('Deadband',hand(band)),
              ('Q-learning',lambda s:ACTIONS[q[np.searchsorted(EDGES,s)].argmax(axis=1)])]
    n=1000
    shots=8
    records=[]
    for j,(name,policy) in enumerate(policies):
        x,motion,meter=paths(91633,n)
        bins=[]
        for k in range(STEPS):
            action=policy(x+meter[k])
            x=np.clip(.98*x+motion[k]+action,-2,2)
            bins.append(np.rint(noise(x)/.00025).astype(int))
        bins=np.stack(bins)
        totals=np.zeros(n,dtype=int)
        for i in np.unique(bins):
            _,episodes=np.where(bins==i)
            p=i*.00025
            c=stim.Circuit.generated('surface_code:rotated_memory_z',distance=5,rounds=5,after_clifford_depolarization=p)
            m=pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
            sampler=c.compile_detector_sampler(seed=600000+j*1000+int(i))
            for start in range(0,len(episodes),5000):
                batch=episodes[start:start+5000]
                a,b=sampler.sample(len(batch)*shots,separate_observables=True)
                errors=(m.decode_batch(a)!=b).reshape(len(batch),shots).sum(axis=1)
                np.add.at(totals,batch,errors)
        records.extend(dict(policy=name,episode=i,n=STEPS*shots,errors=v) for i,v in enumerate(totals))
    r=pd.DataFrame(records)
    r.to_csv('data/replay.csv',index=False)
    print(r.groupby('policy').errors.sum()/(n*STEPS*shots))
