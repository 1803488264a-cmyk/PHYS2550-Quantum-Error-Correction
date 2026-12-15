# Learning from detection events in quantum memories

Brown University · PHYS 2550 · Fall 2026

This project compares 3D CNN and minimum-weight perfect matching (MWPM) decoders for surface codes at distances 3, 5 and 7. It also reanalyzes published Willow observations and tests feedback control in simulation.

Open [Results.ipynb](Results.ipynb) in Jupyter from the repository root to explore the saved results. Keep the data and figures alongside the notebook. The [course guide](Course_README.md) covers CNN training and the original simulations.

## Project contributions

### Ziqian Yang

**Ziqian Yang was solely responsible for the computational and experimental components of this project**, including model development, experimental design, decoder training, benchmarking, data analysis, and the reproduction and extension of published research.

- **Decoder development and benchmarking.** He developed and trained 3D CNN decoders for surface-code distances 3, 5 and 7 and compared them with MWPM on identical simulated shots.
- **Error analysis.** He analyzed how logical error rates varied with code distance and noise, estimated finite-distance crossings, studied rare errors at low noise and tested decoder performance under mismatched noise models.
- **Feedback control.** He compared Q-learning with a hand-coded rule and no intervention in simulation. He also tested whether a Gaussian policy could learn from detector events.
- **Willow data and paper reproduction.** He reanalyzed published Willow data, reproduced the decay fits for Fig. 3b, independently decoded selected hardware records with MWPM and reconstructed the plotted trajectories in Fig. 4c.
- **Reproducibility.** He organized the scripts, trained weights, saved data, figures, validation checks and results notebook for the team to inspect and reproduce the analyses.

### Aradhya Jain

**Aradhya Jain authored the Results section of the report and reviewed the write-up as a whole.**

- **Results synthesis.** He turned the full set of experiments into the paper's Results section: CNN vs. MWPM benchmarks at distances 3, 5 and 7, finite-distance threshold estimates, low-noise rare-event analysis, noise-mismatch tests, both reinforcement-learning control studies and the Willow hardware reanalysis. He tied each result back to the theory developed in the QEC and Machine Learning sections.
- **Technical review.** He checked the codebase and saved outputs to confirm that the architecture, training settings, statistics and figures reported in the paper match what was actually run.
- **Overall review.** He reviewed the full report for consistency between sections.

### AI assistance

Ziqian Yang used ChatGPT to assist with experimental code generation and execution, output analysis, and figure preparation.

Aradhya Jain used Claude Opus 5.5 (Extra effort) to assist with analyzing the saved results and drafting the Results section.

## Find an experiment

| Experiment | Source | Saved results |
|---|---|---|
| CNN and MWPM comparison | [Architecture](code/decoders.py) and [training and evaluation](code/run_decoding.py) | [Error curves](figures/distance.png) and [noise mismatch](figures/shift.png) |
| Drift control using Q-learning | [control.py](code/control.py) penalizes squared residual drift and charges 0.025 for each adjustment. | [No action, rule and Q-learning](figures/control.png) |
| Detector feedback using a Gaussian policy | [feedback.py](replication/code/feedback.py) rewards a lower detector-event rate. Logical failures are measured separately for evaluation. | [Simulation data](replication/data/feedback.csv) |
| Willow data analysis | [Decay fits](replication/code/figure3.py) and [independent decoding](replication/code/hardware_mwpm.py) | [Decay curves](figures/willow_decay.png) |

## Check the saved results

Run these commands from the repository root in a Python environment with NumPy, pandas and SciPy installed. The checks use the bundled data and do not retrain the models.

```bash
python code/validate.py
python replication/code/check.py
```

## Reproduction targets

| Target | Input | Recomputed output | Remaining limit |
|---|---|---|---|
| Nature Fig. 3b | Actual logical flips and released AlphaQubit2 or calibrated Tesseract predictions | 80 observed points, X/Z decay fits, mean per-cycle error before and after fine-tuning | Original hardware collection and decoder training were carried out by the source authors. |
| Supplementary Table II, d=7 | Released Sparse Blossom predictions; independently decoded random subsets from the hardware detection records | Full archived-pathway fit and two independent PyMatching fits; shot-level disagreement counts | Public PyMatching's correlated algorithm is an available comparator. The original uses a two-step variant. |
| Nature Fig. 4c | Published vector paths in the article | Mean suppression and ratio of temporal standard deviations on epochs 5–1095 | Only plotted trajectories are available in the materials used here. The stability ratio for control-only steering differs from the reported value. |
| Detector-feedback mechanism | New seeded Stim surface-code simulations | Fixed, matched-budget two-probe, and Gaussian RL policies, including the cost of exploration | A 1D actuator uses five-cycle simulations, 32 shots per candidate, and no learned decoder steering. |
| Course extension | Original project simulations and weights | Decoder comparison at d=3,5,7, threshold estimates, readout mismatch and controller baselines | Per-shot course errors have a different denominator from fitted per-cycle hardware errors. |

## Run offline

Python 3.12 was used. Install NumPy, SciPy, pandas, matplotlib, stim==1.16.0, pymatching==2.4.0 and NetworkX for the replication. PyMuPDF is needed only to re-extract the PDF trajectories. The original CNN retraining instructions and CPU PyTorch setup are in Course_README.md.

    python -m pip install -r replication/requirements.txt
    python replication/code/figure3.py
    python replication/code/hardware_mwpm.py
    python replication/code/plots.py
    python replication/code/check.py

The hardware matching script defaults to the 16 bundled detector subsets; no Zenodo download is required. The figure plotting script reads saved simulation results. To regenerate those results first, run:

    python replication/code/feedback.py

The Fig. 4b step-response analysis uses the published XY-amplitude plot, a fixed pre-step level and a free asymptote. The full post-step interval gives 129.0 epochs. Using only the first 400 or 600 epochs gives 128.8 or 136.9 epochs.

The published PDF itself is available via the DOI below. To regenerate the Fig. 4c geometry table from that PDF, run:

    python replication/code/figure4.py /path/to/s41586-026-10759-2.pdf
    python replication/code/response.py /path/to/s41586-026-10759-2.pdf



## Data acquisition and attribution

**Google Quantum AI**, *Data for “Reinforcement Learning Control of Quantum Error Correction”*, Zenodo v2.0.0. https://doi.org/10.5281/zenodo.18896801 . Data license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The full 7,786,791,716-byte ZIP is identified by publisher MD5 ca54323082fcd0e3671d5b90ce45d85c. The default ranged extraction verifies the selected members' CRC32 values against the ZIP central directory. The full archive MD5 is supplied for full-download users. We did not verify it by downloading all 7.8 GB.

The packaged willow_fig3b.zip contains selected original members with paths preserved, plus the authors' README. The shot data consist of actual and predicted observable bits for two calibration conditions and two bases, including 3.2M surface-code and 0.48M colour-code shots. selected_hashes.csv records extracted byte lengths and SHA-256 hashes. The separate mwpm_inputs directory contains derivatives of the same release: randomly selected shot indices, bit-packed detector events, actual and archived observable predictions, the original DEM text and full-set aggregate errors. There is one 10,000-shot subset for each evaluated basis and duration. These are subsets of the hardware observations, not additional independent device runs.

To reacquire source members from Zenodo using HTTP ranges:

    python replication/code/extract_willow.py
    python replication/code/archive_matching.py
    python replication/code/hardware_mwpm.py --rebuild

The extraction and archive scripts also accept --local PATH_TO_FULL_ZIP. The baseline archive layout uses the directory sparse_blossom_decoder_with_si1000_prior; the README calls its underlying pathway correlated matching.

**Volodymyr Sivak et al.**, *Reinforcement learning control of quantum error correction*, Nature 655 (2026). https://doi.org/10.1038/s41586-026-10759-2 . The numerical trajectory reconstruction uses Fig. 4c. No hardware training code is included in the source release. The paper and its supplementary files are available from the publisher. The code and figures for the classroom control simulation are independent.

## Choices that affect comparisons

- Fit per basis with a nuisance amplitude, then average the two rates equally. Absolute binomial weights give conditional fit standard errors. CSVs include residual chi-squared, degrees of freedom and a sensitivity fit dropping the shortest duration.
- In Fig. 4c, equal spacing in epoch avoids oversampling sharp corners added by the plotting software. Paths have already been simplified for display. Epoch samples are serially dependent.
- The new RL objective is negative detector-event density. The simulator has a signed target but never exposes it to the agent. Each policy uses independent measurement randomness. The hidden target is paired across methods within each seed. The two-probe rule and RL each use 1,280 learning shots per epoch. Each evaluation uses 4,000 fresh shots per policy; exploratory evaluation splits these across twenty sampled settings. The noise-informed MWPM graph is used only for scoring. Run-level uncertainty uses twelve independent drift realizations.
- The source paper uses roughly 40 candidates, 4,000 shots per candidate and 25-cycle surface-code memories, a factorized Gaussian, parameter–detector masks and local policy-ratio updates. Our control simulation uses the same learning signal and Gaussian exploration with a simplified on-policy score gradient, a batch-mean baseline and an entropy term. It does not reproduce Willow's update trajectory, initialization, drift amplitudes, large-code scaling.
