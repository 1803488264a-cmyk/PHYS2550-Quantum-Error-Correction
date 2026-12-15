"""Recompute Fig. 3b decay curves from actual and predicted shot bytes."""
import hashlib,json,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

def decay(r,A,e):
    return A*np.exp(r*np.log1p(-2*e))

def fit(g,skip=0):
    g=g.sort_values('rounds').iloc[skip:]
    y=g.observable.to_numpy()
    se=np.sqrt((1-y*y)/g.shots.to_numpy())
    pars,cov=curve_fit(decay,g['rounds'],y,p0=[.99,.001],sigma=se,
                       absolute_sigma=True,bounds=([.5,0],[1.1,.2]))
    r=(y-decay(g['rounds'],*pars))/se
    return dict(A=pars[0],epsilon=pars[1],se=np.sqrt(cov[1,1]),chi2=float(r@r),dof=len(g)-2)

if __name__=='__main__':
    rows=[];manifest=[]
    with zipfile.ZipFile('replication/data/willow_fig3b.zip') as z:
        assert z.testzip() is None
        for meta in sorted(n for n in z.namelist() if n.endswith('metadata.json')):
            root=meta.rsplit('/',1)[0]
            m=json.loads(z.read(meta))
            code='surface' if root.startswith('surface') else 'colour'
            decoder='alphaqubit2_decoder' if code=='surface' else 'tesseract_decoder_with_frequency_calibrated_prior'
            paths=[root+'/obs_flips_actual.b8',root+'/decoding_results/'+decoder+'/obs_flips_predicted.b8']
            def bits(name):
                raw=z.read(name)
                manifest.append(dict(member=name,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw)))
                arr=np.frombuffer(raw,np.uint8)
                assert len(arr)==m['shots'] and (arr<=1).all()
                return arr
            errors=int((bits(paths[0])!=bits(paths[1])).sum())
            assert root.endswith(f"/{m['basis']}/r{m['rounds']:03d}")
            rows.append(dict(code=code,policy='RL' if '_and_rl_' in root else 'Fixed',basis=m['basis'],
                   rounds=m['rounds'],shots=m['shots'],errors=errors,observable=1-2*errors/m['shots']))
    df=pd.DataFrame(rows)
    assert len(df)==80 and not df.duplicated(['code','policy','basis','rounds']).any()
    df.to_csv('replication/data/fig3b_points.csv',index=False)
    pd.DataFrame(manifest).to_csv('replication/data/selected_hashes.csv',index=False)
    fits=pd.DataFrame([dict(code=c,policy=p,basis=b,skip_shortest=k,**fit(g,k))
                       for (c,p,b),g in df.groupby(['code','policy','basis']) for k in [0,1]])
    fits.to_csv('replication/data/fig3b_fits.csv',index=False)
    print(df.shots.sum())
    for name,g in fits.groupby(['code','policy','skip_shortest']):
        print(name,g.epsilon.mean(),np.linalg.norm(g.se)/2)
