"""Regenerate all paper and talk figures from the CSV tables."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t
from pathlib import Path

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':'#203145','text.color':'#172a3c','legend.frameon':False,
                     'pdf.fonttype':42,'svg.fonttype':'none'})
colors=['#136b79','#ce6636','#5753a4']

def save(fig,name):
    fig.savefig(f'figures/{name}.png',dpi=220,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)

def interval(k,n):
    p=k/n
    den=1+1.96**2/n
    center=(p+1.96**2/(2*n))/den
    half=1.96*np.sqrt(p*(1-p)/n+1.96**2/(4*n*n))/den
    return center-half,center+half

if __name__=='__main__':
    r=pd.read_csv('data/main.csv')
    fine=pd.read_csv('data/fine.csv')
    fig,axs=plt.subplots(1,3,figsize=(10,3.2),layout='constrained',gridspec_kw={'width_ratios':[1,1,1.05]})
    for ax,name in zip(axs[:2],['cnn','mwpm']):
        for (d,s),color in zip(r.groupby('distance'),colors):
            ax.plot(100*s.p,100*s[name+'_rate'],'o-',color=color,ms=3,label=f'd = {d}')
            ax.fill_between(100*s.p,100*s[name+'_lo'],100*s[name+'_hi'],color=color,alpha=.16)
        ax.set_ylim(-1,52)
        ax.set_title(name.upper(),loc='left',weight='bold')
        ax.set_xlabel('Gate noise (%)')
    axs[0].set_ylabel('Logical failures per shot (%)')
    axs[0].legend(fontsize=8)
    for (d,s),color in zip(fine.groupby('d'),colors):
        lo,hi=interval(s.errors,s.n)
        axs[2].plot(100*s.p,100*s.errors/s.n,'o-',ms=2.5,color=color)
        axs[2].fill_between(100*s.p,100*lo,100*hi,alpha=.18,color=color)
    axs[2].set(xlabel='Gate noise (%)',ylabel='Logical failures (%)')
    axs[2].set_title('MWPM crossing region',loc='left',weight='bold')
    save(fig,'distance')
    sh=pd.read_csv('data/shift.csv')
    fig,axes=plt.subplots(1,3,figsize=(9.4,2.9),layout='constrained',sharey=True)
    for (d,s),ax in zip(sh.groupby('d'),axes):
        for j,(name,col) in enumerate(zip(['cnn','frozen','informed'],colors)):
            pos=np.arange(4)+(j-1)*.23
            ax.bar(pos,100*s[name]/s.n,.21,color=col,label={'cnn':'CNN','frozen':'Frozen MWPM','informed':'Matched MWPM'}[name])
        ax.set(xticks=np.arange(4),xticklabels=['A','B','C','D'],xlabel='Noise condition')
        ax.set_title(f'd = {d}',loc='left',weight='bold')
    axes[0].set_ylabel('Logical failures (%)')
    axes[0].legend(fontsize=8)
    save(fig,'shift')
    e=pd.read_csv('data/control_episodes.csv')
    h=pd.read_csv('data/replay.csv')
    h['logical']=h.errors/h.n
    q=e.merge(h[['policy','episode','logical']],on=['policy','episode'],validate='one_to_one')
    fig,axes=plt.subplots(1,3,figsize=(9.3,2.75),layout='constrained')
    order=['No action','Deadband','Q-learning']
    for ax,key,title in zip(axes,['mean_p','logical','active'],['Mean gate noise (%)','Logical failures (%)','Active corrections (%)']):
        z=q.groupby('policy')[key].agg(['mean','sem']).loc[order]*100
        ax.bar(range(3),z['mean'],color=colors,width=.64,yerr=1.962*z['sem'],capsize=3)
        ax.set_xticks(range(3),['None','Rule','RL'])
        ax.set_title(title,loc='left',weight='bold')
    save(fig,'control')
