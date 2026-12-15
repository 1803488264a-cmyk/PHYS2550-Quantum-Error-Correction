"""Probe elementary detector-error-model events in the low-noise limit."""
from decoders import *
def probe(d):
    grid=DetectorGrid(circuit_at(d,TRAIN_P))
    model=make_model(grid)
    model.load_state_dict(torch.load(f'models/cnn_d{d}.pt',weights_only=True))
    c=circuit_at(d,1e-7)
    dem=c.detector_error_model(decompose_errors=True).flattened()
    patterns,labels,weights=[],[],[]
    for inst in dem:
        if inst.type!='error':
            continue
        bits=np.zeros(c.num_detectors,dtype=bool)
        label=False
        for target in inst.targets_copy():
            if target.is_relative_detector_id():
                bits[target.val]^=True
            elif target.is_logical_observable_id():
                assert target.val==0
                label=not label
        patterns.append(bits)
        labels.append(label)
        weights.append(inst.args_copy()[0]/1e-7)
    events=torch.from_numpy(np.stack(patterns))
    cnn=(predict_logits(model,grid,events).numpy().ravel()>=0)
    baseline=pymatching.Matching.from_detector_error_model(dem).decode_batch(events.numpy()).ravel()
    empty=predict_logits(model,grid,torch.zeros_like(events[:1])).item()>=0
    assert not empty
    return dict(d=d,terms=len(labels),missed=int((cnn!=labels).sum()),
        cnn_coefficient=np.dot(weights,cnn!=labels),mwpm_coefficient=np.dot(weights,baseline!=labels))
if __name__=='__main__':
    pd.DataFrame([probe(d) for d in DISTANCES]).to_csv('data/low_noise.csv',index=False)
