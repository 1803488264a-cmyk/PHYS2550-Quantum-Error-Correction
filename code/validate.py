from pathlib import Path
import numpy as np
import pandas as pd

r=pd.read_csv('data/main.csv')
assert len(r)==33 and not r.duplicated(['distance','p']).any()
assert set(r.distance)=={3,5,7} and (r.shots==100000).all()
assert (r.groupby('distance').p.nunique()==11).all()
for name in ['cnn','mwpm']:
    rate=r[name+'_errors']/r.shots
    assert np.allclose(rate,r[name+'_rate'])
    assert ((r[name+'_lo']<=rate+1e-15)&(rate<=r[name+'_hi']+1e-15)).all()
assert np.array_equal(r.cnn_errors-r.mwpm_errors,r.only_cnn_wrong-r.only_mwpm_wrong)
s=pd.read_csv('data/shift.csv')
assert len(s)==12 and not s.duplicated(['d','gate','readout']).any()
assert np.array_equal(s.frozen-s.informed,s.only_frozen-s.only_informed)
assert (s.loc[s.readout==0,'frozen']==s.loc[s.readout==0,'informed']).all()
f=pd.read_csv('data/fine.csv')
assert len(f)==69 and (f.n==200000).all()
c=pd.read_csv('data/crossings.csv')
assert len(c)==3 and (c.valid>=3900).all() and np.isfinite(c[['p','lo','hi']]).all().all()
r=pd.read_csv('data/replay.csv')
assert r.n.sum()==3840000 and (r.errors<=r.n).all()
assert len(r)==3000 and not r.duplicated(['policy','episode']).any()
l=pd.read_csv('data/low_noise.csv')
assert (l.mwpm_coefficient==0).all() and (l.cnn_coefficient>=0).all()
print('Validated sweep dimensions, paired counts, rate intervals, crossings, low-noise diagnostics and control replay totals.')
rare=pd.read_csv('data/rare.csv')
pvt=rare.pivot(index='p',columns='d',values='estimate')
assert pvt.shape==(9,3) and np.isfinite(pvt).all().all() and (rare.omitted_mass<1e-9).all()
assert (pvt[3]<pvt[[5,7]].min(axis=1)).all()
# Compare stratified DEM estimates to direct circuit sampling at their common p.
direct=pd.read_csv('data/main.csv')
for v in rare[np.isclose(rare.p,.001)].itertuples():
    row=direct[(direct.distance==v.d)&np.isclose(direct.p,.001)].iloc[0]
    sigma=np.sqrt(v.se**2+row.cnn_rate*(1-row.cnn_rate)/row.shots)
    assert abs(v.estimate-row.cnn_rate)<4*sigma
print('Rare-event estimates agree with circuit sampling at the overlapping noise level within four combined standard errors.')
