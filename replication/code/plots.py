from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t
from figure3 import decay
D=Path('replication/data');F=Path('figures')
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'legend.frameon':False})
colors=['#a43d50','#167b8b','#253546','#c98229']
def write(fig,name):
    fig.savefig(F/(name+'.png'),bbox_inches='tight',dpi=225)
    plt.close(fig)
if __name__=='__main__':
    df=pd.read_csv(D/'fig3b_points.csv');fits=pd.read_csv(D/'fig3b_fits.csv').query('skip_shortest==0')
    fig,axes=plt.subplots(1,2,figsize=(8.5,2.8),layout='constrained')
    for ax,code in zip(axes,['surface','colour']):
        for pol,color in zip(['Fixed','RL'],colors):
            s=df[(df.code==code)&(df.policy==pol)]
            avg=s.groupby('rounds').observable.mean()
            ax.scatter(avg.index,avg,s=21,color=color,label=pol if pol=='RL' else 'Conventional')
            x=np.linspace(s['rounds'].min(),s['rounds'].max())
            g=fits[(fits.code==code)&(fits.policy==pol)]
            ax.plot(x,np.mean([decay(x,v.A,v.epsilon) for v in g.itertuples()],axis=0),color=color,lw=1.4)
        ax.set_title('Surface code · d = 7' if code=='surface' else 'Colour code · d = 5',loc='left')
        ax.set_xlabel('QEC cycles');ax.set_ylabel('Logical observable')
        ax.legend(fontsize=8)
    write(fig,'willow_decay')
    curves=pd.read_csv(D/'fig4c_vector.csv').set_index('epoch')
    feedback=pd.read_csv(D/'feedback.csv')
    means=feedback.groupby(['seed','policy']).agg(errors=('errors','sum'),shots=('shots','sum'),edr=('edr','mean')).reset_index()
    means['ler']=means.errors/means.shots
    means.to_csv(D/'feedback_by_run.csv',index=False)
    m=means.pivot(index='seed',columns='policy',values='ler')
    print('Mean per-shot error, intervals on paired seed differences:')
    print(m.mean())
    for name in ['fixed','heuristic','rl_exploring']:
        diff=m.rl_mean-m[name]
        print(name,100*diff.mean(),100*t.ppf(.975,len(m)-1)*diff.sem())
    fig,axes=plt.subplots(1,2,figsize=(8.6,2.8),layout='constrained',gridspec_kw={'width_ratios':[1.6,1]})
    for s,color in zip(['Fixed','Control','Control + decoder'],colors):
        axes[0].plot(curves.index,curves[s],lw=1,color=color,label=s)
    axes[0].legend(fontsize=7);axes[0].set(xlabel='Published evaluation epoch',ylabel='Normalized logical error',title='Willow · reconstructed Fig. 4c')
    order=['fixed','heuristic','rl_mean','rl_exploring']
    axes[1].bar(range(4),100*m[order].mean(),color=[colors[i] for i in [0,3,1,2]],
                yerr=100*t.ppf(.975,len(m)-1)*m[order].sem(),capsize=2)
    axes[1].set_xticks(range(4),['Fixed','Probe','RL mean','Sampled'],rotation=16)
    axes[1].set(ylabel='Logical failures per shot (%)',title='Simulation · detector feedback')
    write(fig,'willow_control')
