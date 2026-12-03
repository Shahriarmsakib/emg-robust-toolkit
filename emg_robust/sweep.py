"""Builds the 37-config sweep (1 clean baseline + 36 perturbed) and runs it
against a loaded model, writing one row per config to a CSV -- the same
schema used for every result shipped with the paper.

`build_extended_configs` adds the post-review suite (single-channel dropout,
combined faults, per-channel gain); run it with `--suite extended`.
"""
from functools import partial
from pathlib import Path

import pandas as pd
from emg2pose.data import WindowedEmgDataset
from torch.utils.data import ConcatDataset, DataLoader

from . import metrics, perturbations

WINDOW_LENGTH = 10_000  # 5s at 2kHz
STRIDE = 10_000  # non-overlapping windows
BATCH_SIZE = 16
N_SEEDS = 5

NOISE_LEVELS = [("mild", 0.1), ("moderate", 0.3), ("severe", 0.6)]
DROPOUT_LEVELS = [("mild", 1), ("moderate", 2), ("severe", 4)]
AMPLITUDE_LEVELS = [("mild", 0.75), ("moderate", 0.5), ("severe", 0.25)]
SHIFT_LEVELS = [("mild", 40), ("moderate", 100), ("severe", 200)]  # samples @ 2kHz = 20/50/100ms


GAIN_LEVELS = [("mild", 0.75), ("moderate", 0.5), ("severe", 0.25)]  # g_c ~ U(low, 1)
COMBINED = [("dropout", 2), ("noise", 0.3)]  # moderate dropout, then moderate noise


def build_configs(distinct_dropout=False):
    """36 perturbed configs, in the fixed order used throughout the paper:
    noise (3 levels x 5 seeds), dropout (3 x 5), amplitude (3, deterministic),
    temporal shift (3, deterministic). The sweep adds one more row for the
    unperturbed baseline, for 37 total.

    distinct_dropout=True redraws any seed whose dropout channel set repeats
    an earlier seed's (see perturbations.select_distinct_dropout_sets). The
    default, False, is what the paper's results were produced with."""
    configs = []
    for level, alpha in NOISE_LEVELS:
        for seed in range(N_SEEDS):
            configs.append(dict(perturbation="noise", level=level, value=alpha, seed=seed))
    for level, k in DROPOUT_LEVELS:
        sets = perturbations.select_distinct_dropout_sets(k, range(N_SEEDS)) if distinct_dropout else {}
        for seed in range(N_SEEDS):
            cfg = dict(perturbation="dropout", level=level, value=k, seed=seed)
            if distinct_dropout:
                cfg["channels"] = sets[seed]
            configs.append(cfg)
    for level, a in AMPLITUDE_LEVELS:
        configs.append(dict(perturbation="amplitude", level=level, value=a, seed=None))
    for level, shift in SHIFT_LEVELS:
        configs.append(dict(perturbation="temporal_shift", level=level, value=shift, seed=None))
    return configs


def build_extended_configs(n_channels=16):
    """The post-review suite, 36 configs:
    single-channel dropout (each channel alone, 16), combined fault
    (2-channel dropout then alpha=0.3 noise, same seed, 5 seeds) and
    per-channel gain (3 levels x 5 seeds)."""
    configs = [dict(perturbation="single_channel", level="k=1", value=c, seed=None) for c in range(n_channels)]
    for seed in range(N_SEEDS):
        configs.append(dict(perturbation="combined", level="moderate", value=COMBINED, seed=seed))
    for level, low in GAIN_LEVELS:
        for seed in range(N_SEEDS):
            configs.append(dict(perturbation="channel_gain", level=level, value=low, seed=seed))
    return configs


def _value_str(value):
    """CSV form of a config value; combined faults become e.g. 'dropout:2+noise:0.3'."""
    if isinstance(value, (list, tuple)):
        return "+".join(f"{name}:{v}" for name, v in value)
    return value


def build_loader(session_dir: Path, batch_size: int = BATCH_SIZE) -> DataLoader:
    """Windows every .hdf5 file in session_dir into non-overlapping 5-second
    segments and concatenates them into one DataLoader (406 windows for the
    mini subset)."""
    files = sorted(Path(session_dir).glob("*.hdf5"))
    if not files:
        raise FileNotFoundError(f"No .hdf5 files in {session_dir}")
    datasets = [WindowedEmgDataset(hdf5_path=f, window_length=WINDOW_LENGTH, stride=STRIDE) for f in files]
    return DataLoader(ConcatDataset(datasets), batch_size=batch_size, shuffle=False)


def run_sweep(model_adapter, loader, model_name: str, user_session: str, out_path: Path,
              configs=None) -> Path:
    """Evaluate `model_adapter` on `loader` under every config (default: the
    paper's 36, from build_configs()), writing the growing result set to
    `out_path` after each config (so a crash partway through still leaves a
    usable, if partial, CSV)."""
    configs = build_configs() if configs is None else configs
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = []

    landmark, fingertip = metrics.evaluate(loader, model_adapter, perturb_fn=None)
    results.append(dict(model=model_name, user_session=user_session, perturbation="baseline", level="none",
                         value=None, seed=None, landmark_mm=landmark, fingertip_mm=fingertip, dropped_channels=""))
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"baseline: landmark={landmark:.4f} fingertip={fingertip:.4f}")

    for cfg in configs:
        if "channels" in cfg:  # a fixed channel set (distinct_dropout)
            perturb_fn = partial(perturbations.apply_channel_mask, channels=cfg["channels"])
            dropped = ",".join(str(c) for c in cfg["channels"])
        else:
            perturb_fn, dropped = perturbations.make_perturbation(cfg["perturbation"], cfg["value"], cfg["seed"])
        landmark, fingertip = metrics.evaluate(loader, model_adapter, perturb_fn=perturb_fn)
        results.append(dict(model=model_name, user_session=user_session, perturbation=cfg["perturbation"],
                             level=cfg["level"], value=_value_str(cfg["value"]), seed=cfg["seed"],
                             landmark_mm=landmark, fingertip_mm=fingertip, dropped_channels=dropped))
        pd.DataFrame(results).to_csv(out_path, index=False)
        tag = f" channels={dropped}" if dropped else ""
        print(f"{cfg['perturbation']:15s} {cfg['level']:10s} seed={cfg['seed']}: "
              f"landmark={landmark:.4f} fingertip={fingertip:.4f}{tag}")

    print("Done:", out_path)
    return out_path
