# EMG-Robust

A lightweight toolkit for stress-testing EMG-based hand-pose models under controlled input perturbations.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24808973.svg)](https://doi.org/10.5281/zenodo.24808973)
[![arXiv](https://img.shields.io/badge/arXiv-2612.08524-b31b1b.svg)](https://arxiv.org/abs/2612.08524)
[![Preprint](https://img.shields.io/badge/preprint-10.5281%2Fzenodo.24812118-blue)](https://doi.org/10.5281/zenodo.24812118)

Paper (HRI '27 Short Contribution, preprint): [arXiv:2612.08524](https://arxiv.org/abs/2612.08524), also on Zenodo at [doi.org/10.5281/zenodo.24812118](https://doi.org/10.5281/zenodo.24812118)

EMG-Robust applies one perturbation at a time to held-out surface-EMG recordings, at three severity levels: additive noise, channel dropout (the selected channels are zeroed), amplitude scaling, and temporal shift (the signal is delayed, zero-padded at the start). It runs a pose model on the perturbed input and reports how much the 3D hand-landmark error grows relative to clean input. Models plug in through a thin adapter, so the same sweep can be run on other EMG→pose models.

![EMG-Robust pipeline](docs/figure1_pipeline.png)

## Perturbations

| Perturbation | Swept parameter | Mild | Moderate | Severe | Runs per level |
|---|---|--:|--:|--:|---|
| Additive noise | noise std = α · σ<sub>c</sub> | α = 0.1 | 0.3 | 0.6 | 5 seeds |
| Channel dropout | channels zeroed (of 16) | 1 | 2 | 4 | 5 seeds |
| Amplitude scaling | gain | ×0.75 | ×0.5 | ×0.25 | 1 (deterministic) |
| Temporal shift | delay τ | 20 ms | 50 ms | 100 ms | 1 (deterministic) |

σ<sub>c</sub> is the standard deviation of channel *c* within the 5-s window being perturbed. The shift delays the signal (zero-padded at the start) and is applied in samples (40 / 100 / 200 at 2 kHz). It models **signal–target misalignment** within a recorded window (the EMG lags the pose it is scored against); it is an offline stand-in, not closed-loop controller latency. For each model × user, a sweep is 37 runs: 1 clean, 15 noise, 15 dropout, 3 amplitude and 3 shift.

### Extended suite (added after review)

`--suite extended` runs three further perturbations, 36 runs per model × user:

| Perturbation | What it does | Runs |
|---|---|---|
| Single-channel dropout | Zero each of the 16 channels on its own, to rank electrodes by how much losing them hurts | 16 |
| Combined fault | 2-channel dropout, then α = 0.3 noise, same seed for both | 5 seeds |
| Per-channel gain | Scale each channel by its own gain g<sub>c</sub> ~ U(a, 1), a = 0.75 / 0.5 / 0.25 (an electrode-shift stand-in; uniform amplitude scaling is the special case of equal gains) | 3 levels × 5 seeds |

Every operator is in `emg_robust/perturbations.py`, and `compose(f, g, …)` combines any of them into a multi-fault perturbation.

The extended results for all four model × user pairs are in `results/extended/`. `python scripts/make_extended_report.py` (pandas only) summarises them against the paper sweep into `report/extended_summary.csv` and `report/extended_table.{md,tex}`.

## Quick start: reproduce Table 1 and Fig. 2 (no dataset or GPU needed)

```bash
pip install pandas numpy matplotlib   # all that make_report.py needs
python scripts/make_report.py
```

This reads the sweep results shipped in `results/` and writes `report/` in a few seconds. This path only regenerates the tables and figure from the shipped CSVs; it does not rerun any model (see *Run a sweep* for that):

| File | Contents |
|---|---|
| `report/summary.csv` | One row per model × user × perturbation × level: mean and SD of the error in mm, and % change vs. clean, for landmark and fingertip error |
| `report/runs_with_pct.csv` | Every run with its clean baseline and % change |
| `report/table1.tex`, `table1.md` | Table 1: clean and severe-level error (mm) |
| `report/fig2_heatmap.pdf`, `.png` | Fig. 2: % change for all 48 conditions |
| `report/fig2.tex` | LaTeX figure block with caption and `\Description` |

The % change is computed for every run against the clean baseline of the same model and user session, `(perturbed − clean) / clean × 100`, and then averaged over seeds. Negative values are kept, not clipped. Use `--metric fingertip` for the same report on fingertip error, and `--readme README.md` to refresh the results table below.

Want a feel for the perturbations themselves first? `notebooks/demo.ipynb` runs the real `emg_robust/perturbations.py` functions on a synthetic signal and a toy model — add `torch` (CPU) to the three packages above and it needs no dataset, checkpoints or GPU either.

## Run a sweep

One-time setup — emg2pose and its UmeTrack submodule aren't on PyPI, and the repo needs a small patch to import under Python 3.13 (it was written for 3.10; a type-hint style that needs deferred annotation evaluation). `bash scripts/setup_emg2pose.sh` does the steps below for you:

```bash
git clone https://github.com/facebookresearch/emg2pose.git emg2pose_repo
python -c "
from pathlib import Path
p = Path('emg2pose_repo/emg2pose/kinematics.py')
src = p.read_text()
if 'from __future__ import annotations' not in src:
    p.write_text('from __future__ import annotations\n' + src)
"
pip install -e emg2pose_repo -e emg2pose_repo/emg2pose/UmeTrack
pip install -r requirements.txt
```

`emg2pose` declares no pip dependencies of its own (it expects its conda environment), so `requirements.txt` also lists the packages it imports (`joblib`, `h5py`, `scipy`).

Then run a sweep:

```bash
python scripts/run_sweep.py --model neuropose --user 1
python scripts/run_sweep.py --model vemg2pose --user 2
python scripts/run_sweep.py --model neuropose --user 1 --suite extended   # post-review suite
```

**Runtime and hardware.** No GPU is needed. On a laptop CPU (Apple Silicon, 10 cores) one 37-run sweep takes about 4–12 minutes, peaks at ≤ 2.1 GB of RAM, and the first run downloads about 2.5 GB in total (checkpoints, the mini subset, and the part of the full archive streamed for User 2). Reproducing all four sweeps this way matches the shipped CSVs to within 4 × 10⁻⁶ mm.

`--model` is `neuropose` or `vemg2pose`; `--user` is `1` or `2`. The official checkpoints and both held-out sessions (the mini subset for User 1, a second session streamed from the full archive for User 2) are downloaded automatically into `.cache/` on first use — no manual data setup needed. Add `--out <path>` to override the default `results/final_<model>_user<N>.csv`, or `--cache <dir>` to change where downloads are cached. `--suite extended` writes to `results/extended/` and `--distinct-dropout` to `results/distinct_dropout/`, so neither overwrites the paper's CSVs. Each sweep writes one CSV to `results/`, with one row per run:

| Column | Meaning |
|---|---|
| `model` | Model name (`neuropose`, `vemg2pose`, …) |
| `user_session` | emg2pose **user** ID of the held-out user (the `user` column of emg2pose's `metadata.csv`; the column name is kept for compatibility) |
| `perturbation` | `baseline`, `noise`, `dropout`, `amplitude` or `temporal_shift`; the extended suite adds `single_channel`, `combined` and `channel_gain` |
| `level` | `none`, `mild`, `moderate` or `severe` |
| `value` | Swept parameter: α (noise), channels zeroed (dropout), gain (amplitude), delay in samples (temporal shift), channel index (single channel), lower gain bound a (channel gain), or e.g. `dropout:2+noise:0.3` (combined) |
| `seed` | Random seed (stochastic perturbations only) |
| `landmark_mm` | 3D hand-landmark distance (Euclidean, mm) |
| `fingertip_mm` | Same, fingertip landmarks only (mm) |
| `dropped_channels` | Channel indices zeroed (dropout only) |

`make_report.py` takes the user label (U1, U2, …) from `user<N>` in the file name, e.g. `final_neuropose_user1.csv`.

## Add your own model

`emg_robust/adapter.py` wraps a loaded model in a class with one method:

```python
class ModelAdapter:
    def predict(self, batch: dict):
        """batch = {"emg", "joint_angles", "no_ik_failure"}; returns (pred, target, mask)
        in emg2pose's own format, which emg_robust/metrics.py feeds straight into
        emg2pose.metrics.LandmarkDistances."""
```

This one method is the whole interface: `predict(batch) -> (pred, target, mask)`. `load_model(name, ckpt_dir)` builds it for emg2pose's own checkpoints (`"neuropose"`, `"vemg2pose"`). To stress-test a different EMG→pose model, write your own loader returning an object with that same `.predict()` signature — nothing else in the toolkit (perturbations, metrics, sweep, report) depends on the model's internals, only on this one call. For example, a plain PyTorch model that maps EMG directly to joint angles (no FK, no mask):

```python
class PlainModelAdapter:
    def __init__(self, model):
        self.model = model

    def predict(self, batch):
        pred_angles = self.model(batch["emg"])          # [batch, time, 20]
        return pred_angles, batch["joint_angles"], batch["no_ik_failure"]

model_adapter = PlainModelAdapter(your_loaded_model)
loader = sweep.build_loader(session_dir)
sweep.run_sweep(model_adapter, loader, "your_model", user_session, out_path)
```

## Results

<!-- report:table1:start -->
Landmark error (mm), clean vs. **severe** level (± = SD over 5 seeds):

| Model | User | Clean | Noise | Dropout | Amp. | Shift |
|---|---|--:|--:|--:|--:|--:|
| NeuroPose | U1 | 18.95 | 28.68 ± 0.02 | 25.28 ± 1.34 | 22.45 | 20.59 |
|  | U2 | 20.16 | 25.41 ± 0.06 | 25.45 ± 1.22 | 20.95 | 21.33 |
| vemg2pose | U1 | 16.56 | 21.45 ± 0.08 | 22.66 ± 1.29 | 19.71 | 20.10 |
|  | U2 | 18.63 | 22.16 ± 0.06 | 23.20 ± 1.33 | 21.52 | 21.08 |
<!-- report:table1:end -->

<img src="report/fig2_heatmap.png" width="560" alt="Fig. 2: heatmap of the increase in landmark error vs. clean for every perturbation, severity, model and user">

Fig. 2: Increase in landmark error (%) relative to each user–model clean baseline; darker cells are larger increases. Noise and dropout cells average 5 seeds, except mild dropout, where a seed collision (see *Notes and limitations*) leaves 4 distinct channel sets across the 5 runs.

## Notes and limitations

- **Scope.** Two held-out emg2pose users (U1 = user `d387095792`, U2 = user `29ddab35d7`) and two models. The results demonstrate the toolkit; they are not a statistical comparison of models.
- **Mild dropout.** Seeds 0 and 2 both drop channel 13, so the mild level covers 4 distinct channel sets in 5 runs. The shipped results are reported as-run, without resampling to avoid the collision. `make_report.py` prints this check whenever it finds repeated channel sets. For new sweeps, `--distinct-dropout` redraws any repeated set, and the extended suite's single-channel dropout tests every channel exactly once.
- **Evaluation details.** No windows are excluded: each file is cut into non-overlapping 5-s windows (406 for U1, 472 for U2) and only the incomplete last window of each file is dropped. Time points with hand-tracking (IK) failures are masked inside emg2pose's metric, not removed. Every configuration and both models use the same windows and mask. Each window is predicted independently (vemg2pose's LSTM state is reset every forward pass and each window starts from a zero pose). vemg2pose's first 895 ms per window is unscored context, so the zero-padded part of a temporal shift does not reach its scored span.
- **User 2 selection.** `data.py` streams the full archive and takes the first held-out-user session other than User 1's; rerunning it fetches the same session.
- **Scope of the results.** They measure offline sensitivity to input perturbations, not effects on a robot, usability or safety. Seed-to-seed spread is not between-person variation. The U2 amplitude result holds for uniform scaling; with per-channel gain the U2 ranking of the two models flips.
- **Noise scale.** σ<sub>c</sub> is computed per window, so the noise level follows each window's own signal level.
- **Fingertip error** is in `report/summary.csv`. Its % change closely tracks landmark error (r = 0.997 across the 48 conditions).

## Repository layout

```
emg-robust/
├── emg_robust/
│   ├── perturbations.py   # the perturbation operators
│   ├── adapter.py         # loads a model (NeuroPose, vemg2pose, or your own)
│   ├── metrics.py         # landmark-distance evaluation (wraps emg2pose.metrics)
│   ├── data.py            # fetches checkpoints + the two held-out sessions
│   └── sweep.py           # builds the 37-config sweep (and the extended suite) and runs it
├── scripts/
│   ├── run_sweep.py       # CLI: run the sweep for one model and user
│   ├── make_report.py     # Table 1, Fig. 2 and summary CSVs from results/
│   └── make_extended_report.py  # extended-suite table from results/extended/
├── results/               # sweep CSVs used in the paper
│   └── extended/          # extended-suite CSVs (single channel, combined, per-channel gain)
├── report/                # generated by make_report.py
├── notebooks/demo.ipynb
├── tests/                 # pytest; needs only numpy and torch
├── docs/figure1_pipeline.png
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

## Data, models and licenses

The emg2pose dataset, code and pretrained checkpoints are released by their authors under CC BY-NC-SA 4.0, and UmeTrack under CC BY-NC 4.0. Neither is redistributed here; `scripts/run_sweep.py` downloads them automatically from the [emg2pose repository](https://github.com/facebookresearch/emg2pose) and its own public S3 bucket.

EMG-Robust's own code (everything in `emg_robust/` and `scripts/`) is released under the MIT License (see `LICENSE`) — it only imports emg2pose, it does not copy any of its source.

`make_report.py` was tested with Python 3.11, pandas 3.0, NumPy 2.4 and Matplotlib 3.10.

## Tests

```bash
pip install numpy torch pytest
pytest
```

The tests cover the operators only (fixed seeds give the same output, severity 0 leaves the signal unchanged, the extended operators behave as documented) and need no dataset, checkpoints or emg2pose.

## Citation

If you use EMG-Robust, please cite:

```bibtex
@inproceedings{sakib2027emgrobust,
  title     = {{EMG-Robust}: A Lightweight Stress-Testing Toolkit for {EMG}-Based Human-Robot Interfaces},
  author    = {Sakib, Shahriar M. and Hafiz, Khandaker Nusaiba},
  booktitle = {Proceedings of the 2027 ACM/IEEE International Conference on Human-Robot Interaction (HRI '27)},
  year      = {2027},
  publisher = {ACM}
}
```

Until the proceedings are out, the preprint can be cited as:

```bibtex
@misc{sakib2026emgrobustpreprint,
  title     = {{EMG-Robust}: A Lightweight Stress-Testing Toolkit for {EMG}-Based Human-Robot Interfaces},
  author    = {Sakib, Shahriar M. and Hafiz, Khandaker Nusaiba},
  year      = {2026},
  eprint    = {2612.08524},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url       = {https://arxiv.org/abs/2612.08524},
  note      = {Preprint. Accepted at HRI '27}
}
```

The paper preprint is on arXiv: [2612.08524](https://arxiv.org/abs/2612.08524), with a copy on Zenodo: [10.5281/zenodo.24812118](https://doi.org/10.5281/zenodo.24812118). The software release is archived separately: [10.5281/zenodo.24808973](https://doi.org/10.5281/zenodo.24808973). The ACM DOI of the paper will be added once the proceedings are published.
