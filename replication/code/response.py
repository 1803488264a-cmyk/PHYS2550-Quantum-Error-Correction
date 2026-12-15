"""Fit the displayed XY-amplitude step response in Fig. 4b, independent of Fig. 4c."""
import sys
from pathlib import Path
import fitz
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
def recover(path):
    with fitz.open(path) as d: lines=d[3].get_drawings()
    pair=[v for v in lines if 64<v['rect'].x0<66 and 318<v['rect'].y0<323 and v['rect'].width>65]
    step,observed=sorted(pair,key=lambda v:len(v['items']))
    x0,y0=step['items'][0][1];x1,y1=step['items'][1][2]
    # Tick marks at epochs 0 and 1000. Step timing uses the midpoint of the dashed transition.
    xticks=sorted(v['rect'].x0 for v in lines if 64<v['rect'].x0<136 and
                  v['rect'].width<.01 and 2<v['rect'].height<4 and 402<v['rect'].y0<404)
    assert len(xticks)>=3
    # Label centers recovered from the PDF: epoch 1000 at x=123.72 pt.
    tick=min(xticks,key=lambda x:abs(x-123.72))
    scale=1000/(tick-x0)
    t0=((step['items'][1][1].x+x1)/2-x0)*scale
    pts=np.asarray([tuple(observed['items'][0][1])]+[tuple(v[2]) for v in observed['items']])
    t=(pts[:,0]-x0)*scale
    epoch=np.arange(0,np.floor(t[-1]/5)*5+1,5)
    y=np.interp(epoch,t,(pts[:,1]-y0)/(y1-y0))
    return pd.DataFrame(dict(epoch=epoch,step_epoch=t0,response=y))
def estimate(g):
    u=g.epoch.to_numpy()-g.step_epoch.iloc[0]
    y=g.response.to_numpy()
    base=y[u<0].mean()
    rows=[]
    for stop in [400,600,np.inf]:
        keep=(u>=0)&(u<=stop)
        def fn(t,amplitude,tau):return base+amplitude*(1-np.exp(-t/tau))
        pars,_=curve_fit(fn,u[keep],y[keep],p0=[1.,130.],bounds=([.2,1],[1.8,1500]))
        rows.append(dict(window_after_step=stop,tau_epochs=pars[1],asymptotic_change=pars[0]))
    return pd.DataFrame(rows)
if __name__=='__main__':
    g=recover(sys.argv[1]);g.to_csv('replication/data/fig4b_vector.csv',index=False)
    est=estimate(g);est.to_csv('replication/data/fig4b_response.csv',index=False);print(est)
