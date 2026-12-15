"""Learn drift compensation; all policies get the same noisy calibration readings."""
import numpy as np
import pandas as pd
from scipy.stats import t

STEPS = 160
ACTIONS = np.array([-0.20, 0., 0.20])
EDGES = np.linspace(-1.05, 1.05, 30)
COST = 0.025

def noise(x):
    return np.minimum(0.030, 0.003 + 0.012*x*x)

def paths(seed,n):
    rng=np.random.default_rng(seed)
    return rng.normal(0,0.25,n), rng.normal(0,0.11,(STEPS,n)), rng.normal(0,0.14,(STEPS+1,n))

def rollout(policy, disturbances):
    x, motion, meter=disturbances
    x=x.copy()
    losses, probs, acts=[],[],[]
    for k in range(STEPS):
        action=policy(x+meter[k])
        x=np.clip(.98*x + motion[k] + action,-2,2)
        probs.append(noise(x))
        acts.append(action!=0)
        losses.append(x*x+COST*(action!=0))
    return np.mean(losses,axis=0),np.mean(probs,axis=0),np.mean(acts,axis=0)

def hand(band):
    return lambda s: np.where(abs(s)>band,-.2*np.sign(s),0.)

def learn():
    # One shared table, trained with independent sequential episodes and noisy state.
    rng=np.random.default_rng(2841)
    q=np.zeros((len(EDGES)+1,3))
    visits=np.zeros_like(q)
    for epoch in range(2500):
        x=rng.normal(0,.25)
        s=np.searchsorted(EDGES,x+rng.normal(0,.14))
        for step in range(STEPS):
            a=rng.integers(3) if rng.random()<max(.08,.6*(1-epoch/2000)) else np.argmax(q[s])
            x=np.clip(.98*x+rng.normal(0,.11)+ACTIONS[a],-2,2)
            new_s=np.searchsorted(EDGES,x+rng.normal(0,.14))
            reward=-x*x-COST*(a!=1)
            visits[s,a]+=1
            lr=max(.007,visits[s,a]**(-.65))
            q[s,a]+=lr*(reward+.90*q[new_s].max()-q[s,a])
            s=new_s
    return q

if __name__=='__main__':
    q=learn()
    np.save('models/drift_q.npy',q)
    val=paths(778,256)
    bands=np.arange(.05,.451,.025)
    band=min(bands,key=lambda b:rollout(hand(b),val)[0].mean())
    test=paths(91633,1000)
    policies={'No action':lambda s:np.zeros_like(s),'Deadband':hand(band),
              'Q-learning':lambda s:ACTIONS[np.argmax(q[np.searchsorted(EDGES,s)],axis=1)]}
    rows=[]
    for name,policy in policies.items():
        cost,p,active=rollout(policy,test)
        rows.extend(dict(policy=name,episode=i,cost=c,mean_p=pp,active=ac) for i,(c,pp,ac) in enumerate(zip(cost,p,active)))
    df=pd.DataFrame(rows)
    df.to_csv('data/control_episodes.csv',index=False)
    pivot=df.pivot(index='episode',columns='policy',values='mean_p')
    for a in ['No action','Deadband']:
        diff=100*(pivot['Q-learning']-pivot[a])
        half=t.ppf(.975,len(diff)-1)*diff.sem()
        print(f'Q minus {a}, percentage points: {diff.mean():.6f} [{diff.mean()-half:.6f}, {diff.mean()+half:.6f}]')
    print(f'Validation-selected deadband: {band:.3f}')
    print(df.groupby('policy')[['mean_p','active','cost']].mean())
