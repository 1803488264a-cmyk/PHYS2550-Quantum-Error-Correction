"""Run from the project root: python code/run_decoding.py"""
from pathlib import Path
import json
from decoders import (DISTANCES, NOISE, TRAIN_P, train_decoder, circuit_at, evaluate,
                      predict_logits, sample, wilson, torch, stim, pymatching, np, pd)

def matching(c):
    return pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))

def save_table(rows, name):
    pd.DataFrame(rows).to_csv(Path('data') / name, index=False)

def shifts(d, model, grid):
    rows = []
    for j,(gate,readout) in enumerate([(0.005,0), (0.005,0.005), (0.005,0.015), (0,0.005)]):
        c = stim.Circuit.generated('surface_code:rotated_memory_z',distance=d,rounds=d,
              after_clifford_depolarization=gate,before_measure_flip_probability=readout)
        x,y=sample(c,100_000,200_000+d*100+j)
        assert c.get_detector_coordinates()==circuit_at(d,TRAIN_P).get_detector_coordinates()
        cnn=(predict_logits(model,grid,x).numpy()>=0)
        frozen=matching(circuit_at(d,TRAIN_P)).decode_batch(x.numpy())
        informed=matching(c).decode_batch(x.numpy())
        assert cnn.shape==frozen.shape==informed.shape==y.shape
        wrong=[a!=y.numpy() for a in (cnn,frozen,informed)]
        rows.append(dict(d=d,gate=gate,readout=readout,n=len(y),cnn=int(wrong[0].sum()),
            frozen=int(wrong[1].sum()),informed=int(wrong[2].sum()),
            only_frozen=int((wrong[1]&~wrong[2]).sum()),only_informed=int((~wrong[1]&wrong[2]).sum())))
    return rows

if __name__=='__main__':
    main_rows,shift_rows=[],[]
    for d in DISTANCES:
        model,grid=train_decoder(d)
        torch.save(model.state_dict(),f'models/cnn_d{d}.pt')
        main_rows.extend(evaluate(d,model,grid))
        shift_rows.extend(shifts(d,model,grid))
        save_table(main_rows,'main.csv')
        save_table(shift_rows,'shift.csv')
        print('completed distance',d,flush=True)
