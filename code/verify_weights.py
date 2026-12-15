"""Verify the stored CNN checkpoints on the original training-noise test split."""
import pandas as pd
from decoders import (DISTANCES, NOISE, TRAIN_P, circuit_at, sample, make_model, DetectorGrid,
                      predict_logits, torch)

if __name__=='__main__':
    rows=pd.read_csv('data/main.csv')
    for d in DISTANCES:
        circuit=circuit_at(d,TRAIN_P)
        grid=DetectorGrid(circuit)
        model=make_model(grid)
        model.load_state_dict(torch.load(f'models/cnn_d{d}.pt',map_location='cpu',weights_only=True))
        events,truth=sample(circuit,100_000,1000*d+NOISE.index(TRAIN_P))
        hits=int(((predict_logits(model,grid,events)>=0)!=truth).sum())
        expected=int(rows.loc[(rows.distance==d)&(rows.p==TRAIN_P),'cnn_errors'].item())
        print(f'd={d}: {hits} errors (archived {expected})')
        if hits!=expected:
            raise RuntimeError('Count differs; check Stim version and CPU SIMD sampling backend.')
