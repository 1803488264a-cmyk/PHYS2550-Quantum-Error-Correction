# PHYS 2550 — Surface-code memory decoding

Open Results.ipynb from this directory to explore all archived data. The figures and tables use the final saved checkpoints, including a fresh training run at distance 7. The ZIP contains the data and models required to inspect the results offline.

## Reproduce

Use Python 3.12 on CPU. From this directory, create a new virtual environment and install the experiment dependencies. For a CPU-only Linux installation you may install the torch wheel from the PyTorch CPU index first.

    python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements.txt
    python code/validate.py
    python code/verify_weights.py

To regenerate the experiments, run the commands below in order in an extracted working copy. These programs replace outputs inside that copy. Rounding, thread libraries, PyTorch kernels, and Stim's SIMD sampler can change results across machines. The saved checkpoints and CSVs define the reported run.

    python code/run_decoding.py
    python code/refine.py
    python code/low_noise.py
    python code/rare.py
    python code/control.py
    python code/replay.py
    python code/figures.py
    python code/rare_figure.py
    python code/validate.py


## What each output measures

| File in data/ | Unit and interpretation |
|---|---|
| main.csv | 33 matched test settings, 100,000 shots each. CNN and matching predictions use identical input shots. Rates are per complete memory shot. Wilson intervals cover shot variation conditional on the fitted weights. |
| fine.csv, crossings.csv | 23 independent gate-noise points per distance, 200,000 shots per point. Linear interpolation and 4,000 binomial bootstrap replications give finite-distance crossing estimates. The interval conditions on a root in the sampled range. |
| low_noise.csv | Counts of isolated DEM mechanisms whose detector signature predicts the wrong logical frame. The coefficient is evaluated with probabilities at p = 1e-7 divided by p. |
| rare.csv | Count-stratified CNN error estimates, Monte Carlo standard errors and omitted probability mass. Zero- and single-event terms are integrated exactly at each p. At p = 0.001 all three estimates agree with the direct circuit simulation within four combined standard errors. |
| shift.csv | Four gate/readout noise combinations per distance, 100,000 fresh shots each. Frozen and informed MWPM are evaluated on the same shots as the CNN. |
| control_episodes.csv | Physical noise, intervention frequency and control cost by held-out trajectory. Histories are matched across policies. |
| replay.csv | End-to-end distance-5 MWPM logical errors by episode. Shot randomness is independent by policy, while drift and telemetry disturbances are shared. |
| training.log, checkpoints.log, control.log | Validation history, independent checkpoint recount and paired controller comparisons from the archived run. |

## Experimental interpretation

The decoder observes parity changes across space and time. Each nonzero detector event is an input, and the simulated logical-observable flip is the target. The plotting convention converts the probabilities in the CSVs into percentages. The 0.0030%–0.0050% CNN crossover corresponds to p = 0.00003–0.00005. It involves only distances 5 and 7, under the archived weights. The fine MWPM crossings occur at much larger gate probabilities.

The controller is a separate simulated calibration experiment. It observes a noisy signed proxy for drift and acts before the next error-correction circuit. It never observes the hidden test label. The handwritten rule uses a deadband selected on separate validation trajectories. In circuit replay the matching decoder is told the binned gate probability for each setting. This gives all three policies the same decoder-information convention.

## References

- O. Higgott and C. Gidney, *Sparse Blossom*. https://doi.org/10.22331/q-2025-01-20-1600
- J. Bausch et al., *Learning high-accuracy error decoding for quantum processors*. https://doi.org/10.1038/s41586-024-08148-8
- C. Gidney, *Stim: a fast stabilizer circuit simulator*. https://doi.org/10.22331/q-2021-07-06-497

See README.md for project credits and AI assistance.
