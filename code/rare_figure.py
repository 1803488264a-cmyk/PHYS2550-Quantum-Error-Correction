import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ra=pd.read_csv('data/rare.csv')
pivot=ra.pivot(index='p',columns='d',values='estimate')
print(pivot)
assert pivot.shape==(9,3)
a=(pivot[7]-pivot[5]).to_numpy()
ix=np.flatnonzero(np.sign(a[:-1])!=np.sign(a[1:]))
assert len(ix)==1
i=ix[0]; l,h=pivot.index[i:i+2]
se=ra.pivot(index='p',columns='d',values='se')
def bounds(row):
    diff=pivot.loc[row,7]-pivot.loc[row,5]
    return diff,1.96*np.hypot(se.loc[row,7],se.loc[row,5])
print('rare bracket',l,h,bounds(l),bounds(h))
fig,ax=plt.subplots(1,2,figsize=(8.5,2.55),layout='constrained')
for (d,g),co in zip(ra.groupby('d'),['#136b79','#ce6636','#5753a4']):
    ax[0].plot(100*g.p,100*g.estimate,'o-',label=f'd = {d}',ms=3,color=co)
ax[0].set(xscale='log',yscale='log',xlabel='Gate noise (%)',ylabel='CNN logical failures (%)')
ax[0].legend(fontsize=8,frameon=False)
diff=pivot[7]-pivot[5]; sig=np.hypot(se[7],se[5])
sl=pivot.index<=.0001
ax[1].errorbar(100*pivot.index[sl],1e6*diff[sl],1.96e6*sig[sl],fmt='o-',color='#5753a4',capsize=3,ms=3)
ax[1].axhline(0,color='.55',ls='--',lw=.8)
ax[1].set(xlabel='Gate noise (%)',ylabel='Excess d = 7 errors per million')
for q in ax:q.spines[['top','right']].set_visible(False)
fig.savefig('figures/rare.png',dpi=220,bbox_inches='tight')
