"""Recover the displayed vector paths of panel 4c from the published Nature PDF."""
import argparse
import fitz
import numpy as np
import pandas as pd

def extract(pdf):
    with fitz.open(pdf) as doc:paths=doc[3].get_drawings()
    lines=[u for u in paths if len(u['items'])>150 and 178<u['rect'].x0<182 and 320<u['rect'].y0<400 and u['rect'].x1>265]
    assert len(lines)==3
    rows=[]
    for u in lines:
        rgb=u['color']
        name='Fixed' if rgb[0]>.7 else ('Control' if rgb[2]>.5 else 'Control + decoder')
        assert all(v[0]=='l' for v in u['items'])
        pts=np.array([tuple(u['items'][0][1])]+[tuple(v[2]) for v in u['items']])
        assert np.all(np.diff(pts[:,0])>=-1e-4)
        epochs=(pts[:,0]-179.8103)*1000/(258.6164-179.8103)
        values=1+(369.3075-pts[:,1])*.2/(369.3075-344.2613)
        # Common evaluation epochs inside support; some plotted points were simplified.
        for e in range(5,1096,5):
            if e>=epochs.min()-.1 and e<=epochs.max()+.1:
                rows.append(dict(policy=name,epoch=e,normalized_ler=np.interp(e,epochs,values)))
    return pd.DataFrame(rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('pdf')
    frame=extract(parser.parse_args().pdf)
    pivot=frame.pivot(index='epoch',columns='policy',values='normalized_ler').dropna()
    pivot.to_csv('replication/data/fig4c_vector.csv')
    print(pivot.agg(['mean','std']))
    print(1-pivot.mean()/pivot.Fixed.mean(),pivot.Fixed.std()/pivot.std())
