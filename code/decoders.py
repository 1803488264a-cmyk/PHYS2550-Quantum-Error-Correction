import copy
import numpy as np
import pandas as pd
import torch
import stim
import pymatching
import matplotlib.pyplot as plt
from torch import nn

DISTANCES = (3, 5, 7)
NOISE = (0.001, 0.003, 0.005, 0.007, 0.009, 0.011, 0.013, 0.015, 0.020, 0.025, 0.030)
TRAIN_P = 0.005
torch.set_num_threads(2)
print(f"Stim {stim.__version__}, PyMatching {pymatching.__version__}, torch {torch.__version__}")

def circuit_at(d, p):
    return stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d,
                                  after_clifford_depolarization=p)

def sample(circuit, shots, seed):
    events, flips = circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    return torch.from_numpy(events), torch.from_numpy(flips)

class DetectorGrid:
    def __init__(self, circuit):
        coords = circuit.get_detector_coordinates()
        xyz = np.array([coords[i] for i in range(circuit.num_detectors)])
        x, y, t = [np.unique(axis, return_inverse=True)[1] for axis in xyz.T]
        self.shape = tuple(int(axis.max()+1) for axis in (t,y,x))
        self.indices = np.ravel_multi_index((t,y,x), self.shape)
        assert len(np.unique(self.indices)) == circuit.num_detectors

    def encode(self, events):
        data = torch.zeros((len(events), int(np.prod(self.shape))))
        data[:, self.indices] = events.float()
        return data.reshape(len(events), 1, *self.shape)

def make_model(grid):
    features = 16 * int(np.prod(np.array(grid.shape) - 1))
    return nn.Sequential(nn.Conv3d(1, 16, kernel_size=2), nn.ReLU(), nn.Flatten(),
                         nn.Linear(features, 64), nn.ReLU(), nn.Linear(64, 1))

@torch.no_grad()
def predict_logits(model, grid, events):
    model.eval()
    return torch.cat([model(grid.encode(batch)) for batch in events.split(512)])

def train_decoder(d):
    torch.manual_seed(2550)
    circuit = circuit_at(d, TRAIN_P)
    grid = DetectorGrid(circuit)
    train_x, train_y = sample(circuit, 100_000, 101)
    val_x, val_y = sample(circuit, 20_000, 202)
    check = grid.encode(train_x[:32]).flatten(1)[:, grid.indices]
    assert torch.equal(check.bool(), train_x[:32])
    model = make_model(grid)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    loss_fn = nn.BCEWithLogitsLoss()
    best = float("inf")
    for epoch in range(1, 13):
        model.train()
        for index in torch.randperm(len(train_y)).split(512):
            optimizer.zero_grad()
            loss = loss_fn(model(grid.encode(train_x[index])), train_y[index].float())
            loss.backward()
            optimizer.step()
        logits = predict_logits(model, grid, val_x)
        score = loss_fn(logits, val_y.float()).item()
        print(f"d={d} epoch={epoch} validation BCE={score:.5f}", flush=True)
        if score < best:
            best, best_epoch, state = score, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    print(f"d={d} detectors={len(grid.indices)} grid={grid.shape} selected epoch={best_epoch}")
    return model, grid

def wilson(k, n):
    z = 1.96
    p = k/n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return center-half, center+half

def evaluate(d, model, grid):
    rows = []
    for i, p in enumerate(NOISE):
        circuit = circuit_at(d, p)
        assert circuit.get_detector_coordinates() == circuit_at(d, TRAIN_P).get_detector_coordinates()
        x, y = sample(circuit, 100_000, 1000*d + i)
        cnn_wrong = (predict_logits(model, grid, x) >= 0) != y
        matcher = pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True))
        pred = torch.from_numpy(matcher.decode_batch(x.numpy())).bool()
        assert pred.shape == cnn_wrong.shape == y.shape
        mwpm_wrong = pred != y
        row = dict(distance=d, p=p, shots=len(y), always_zero_errors=int(y.sum()),
                   only_cnn_wrong=int((cnn_wrong & ~mwpm_wrong).sum()),
                   only_mwpm_wrong=int((mwpm_wrong & ~cnn_wrong).sum()))
        for name, wrong in [('cnn', cnn_wrong), ('mwpm', mwpm_wrong)]:
            k = int(wrong.sum())
            row[name+'_errors'] = k
            row[name+'_rate'] = k/len(y)
            row[name+'_lo'], row[name+'_hi'] = wilson(k, len(y))
        assert row['cnn_errors'] - row['mwpm_errors'] == row['only_cnn_wrong'] - row['only_mwpm_wrong']
        rows.append(row)
    return rows
