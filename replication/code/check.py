"""Check input hashes, physical shot counts, independently fitted rates and simulation coverage."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import numpy as np
import pandas as pd
from figure3 import fit
P=Path('replication/data')
with ZipFile(P/'willow_fig3b.zip') as z:
    assert z.testzip() is None
    for row in pd.read_csv(P/'selected_hashes.csv').itertuples():
        assert hashlib.sha256(z.read(row.member)).hexdigest()==row.sha256
p=pd.read_csv(P/'fig3b_points.csv')
assert len(p)==80 and p.shots.sum()==3680000
np.testing.assert_allclose(p.observable,1-2*p.errors/p.shots)
f=pd.read_csv(P/'fig3b_fits.csv').query('skip_shortest==0 and policy=="RL"')
for code,ref,tol in [('surface',.000772,.000009),('colour',.00819,.00014)]:
    groups=p[(p.code==code)&(p.policy=='RL')].groupby('basis')
    mean=np.mean([fit(g)['epsilon'] for _,g in groups])
    np.testing.assert_allclose(mean,f[f.code==code].epsilon.mean(),rtol=1e-7)
    assert abs(mean-ref)<tol
m=pd.read_csv(P/'hardware_mwpm_subset.csv')
assert len(m)==16 and m.shots.sum()==160000 and m.all_shots.sum()==1600000
assert not m.duplicated(['basis','rounds']).any()
for row in m.itertuples():
    with np.load(P/'mwpm_inputs'/f'{row.basis}_{row.rounds:03d}.npz') as v:
        assert len(np.unique(v['index']))==row.shots and v['index'].max()<row.all_shots
        assert (v['truth']!=v['archived']).sum()==row.archived_errors
        for field in ['ordinary','correlated']:
            assert abs(getattr(row,field+'_errors')-row.archived_errors)<=getattr(row,field+'_disagreements')
v=pd.read_csv(P/'fig4c_vector.csv'); assert np.array_equal(v.epoch,np.arange(5,1096,5))
x=pd.read_csv(P/'feedback.csv');assert len(x)==12*80*4 and (x.shots==4000).all()
assert not x.duplicated(['epoch','seed','policy']).any()
print('Verified input hashes, shot-level rates, fits, sampled detector inputs, curve and simulation coverage.')
with ZipFile(P/'willow_fig3b.zip') as truth_zip,ZipFile(P/'willow_archived_matching.zip') as pred_zip:
    assert len(pred_zip.namelist())==16 and pred_zip.testzip() is None
    for row in m.itertuples():
        root=f'surface_code_distance_3_5_7/traditional_calibration_and_rl_fine_tuning/d7_0+0j/{row.basis}/r{row.rounds:03d}/'
        y=np.frombuffer(truth_zip.read(root+'obs_flips_actual.b8'),np.uint8)
        pred=np.frombuffer(pred_zip.read(root+'decoding_results/sparse_blossom_decoder_with_si1000_prior/obs_flips_predicted.b8'),np.uint8)
        assert y.shape==pred.shape==(100000,) and (y!=pred).sum()==row.all_archived_errors
        with np.load(P/'mwpm_inputs'/f'{row.basis}_{row.rounds:03d}.npz') as v:
            assert np.array_equal(v['truth'],y[v['index']]) and np.array_equal(v['archived'],pred[v['index']])
print('Confirmed all 1.6 million archived matching comparisons and exact shot alignment in all independent subsets.')
