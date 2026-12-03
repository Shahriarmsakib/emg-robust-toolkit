"""The EMG-Robust perturbation operators.

The paper's four operators (additive noise, channel dropout, amplitude
scaling, temporal shift) plus three added after review: per-channel gain,
single-channel dropout and combined faults (any operators composed).

Each takes a batch of raw EMG (shape [batch, 16, window_length]) and returns
a perturbed copy. None of them depend on which model or dataset produced the
EMG -- see the paper's Method section for the exact equations these
implement, and `make_perturbation` below for how a sweep config maps to one
of these calls.
"""
from functools import partial

import numpy as np
import torch


def add_gaussian_noise(emg, level_frac, rng):
    """x_c[t] + alpha * sigma_c * N(0,1), where sigma_c is channel c's SD
    within this window and alpha = level_frac.

    `rng` must be a np.random.Generator created ONCE per (level, seed)
    config and reused across every batch in that run. Creating a fresh
    Generator on every call would give every window in the run the same
    noise draw instead of an independent one -- this was a real bug in an
    earlier version of this function; see the paper's reproducibility
    discussion.
    """
    std = emg.std(dim=-1, keepdim=True)
    noise = torch.from_numpy(rng.standard_normal(emg.shape).astype(np.float32))
    return emg + noise * std * level_frac


def select_dropout_channels(n_channels, seed, total_channels=16):
    """Pick `n_channels` of `total_channels` to drop, deterministically from
    (n_channels, seed) alone.

    Call this ONCE per seed, before the run starts. The selection then stays
    fixed for the whole evaluation, modeling a channel that is detached for
    an entire session rather than one re-sampled every window. Because the
    choice depends only on (n_channels, seed), the same seed always selects
    the same channels regardless of model or dataset -- at k=1 (mild
    dropout, 16 possible channels), two of the five seeds landing on the
    same channel is an expected ~48% chance, not a bug (see README).
    """
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(total_channels, size=n_channels, replace=False).tolist())


def select_distinct_dropout_sets(n_channels, seeds, total_channels=16):
    """Like `select_dropout_channels`, but guarantees that no two seeds drop
    the same channel set (the mild-dropout collision in the paper's sweep).

    Seeds are processed in order; a seed whose set repeats an earlier one is
    redrawn from (seed, attempt) until a new set comes up. Returns
    {seed: channels}. The first seed always gets the same set as
    `select_dropout_channels`, and so does every seed that did not collide.
    """
    from math import comb
    if len(seeds) > comb(total_channels, n_channels):
        raise ValueError("more seeds than distinct channel sets")
    chosen, taken = {}, set()
    for seed in seeds:
        channels = select_dropout_channels(n_channels, seed, total_channels)
        attempt = 0
        while tuple(channels) in taken:
            attempt += 1
            rng = np.random.default_rng([seed, attempt])
            channels = sorted(rng.choice(total_channels, size=n_channels, replace=False).tolist())
        taken.add(tuple(channels))
        chosen[seed] = channels
    return chosen


def apply_channel_mask(emg, channels):
    """Zero the given channel indices for every window in the batch."""
    emg = emg.clone()
    emg[:, channels, :] = 0.0
    return emg


def amplitude_scale(emg, scale):
    """x_c[t] * scale."""
    return emg * scale


def temporal_shift(emg, shift_samples):
    """Delay the signal by `shift_samples`, zero-padded at the start.

    A negative value would advance the signal instead; EMG-Robust only uses
    positive delays. This models signal-target misalignment within a
    recorded window (the EMG lags the pose labels it is scored against). It
    is an offline stand-in, not closed-loop controller latency.
    """
    emg = emg.clone()
    if shift_samples == 0:
        return emg
    shifted = torch.zeros_like(emg)
    if shift_samples > 0:
        shifted[:, :, shift_samples:] = emg[:, :, :-shift_samples]
    else:
        shifted[:, :, :shift_samples] = emg[:, :, shift_samples:]
    return shifted


GAIN_SEED_OFFSET = 1000  # gain draws use seed + 1000, so they are independent
                         # of the noise/dropout draws that share the same seed


def sample_channel_gains(low, seed, total_channels=16):
    """One gain per channel, g_c ~ U(low, 1), deterministic from (low, seed).
    Fixed for the whole run, like dropout: an electrode shift changes each
    channel's contact by a different amount and stays that way."""
    rng = np.random.default_rng(GAIN_SEED_OFFSET + seed)
    return rng.uniform(low, 1.0, size=total_channels).astype(np.float32)


def channel_gain(emg, gains):
    """x_c[t] * g_c: a different gain on every channel (an electrode-shift
    stand-in). `amplitude_scale` is the special case of equal gains."""
    gains = torch.as_tensor(gains, dtype=emg.dtype)
    return emg * gains.view(1, -1, 1)


def compose(*fns):
    """Apply several perturbations in order: compose(f, g)(x) = g(f(x)).
    Used for combined faults, e.g. dropout then noise."""
    def combined(emg):
        for fn in fns:
            emg = fn(emg)
        return emg
    return combined


def make_perturbation(perturbation: str, value, seed=None):
    """Build the (perturb_fn, dropped_channels_str) pair for one sweep
    config, exactly as scripts/run_sweep.py's loop expects. `perturb_fn`
    takes a raw EMG batch and returns the perturbed batch; `perturb_fn` is
    None-safe to call with perturbation="baseline" by simply not calling
    this function at all (the sweep's baseline row skips perturbation).
    """
    if perturbation == "noise":
        rng = np.random.default_rng(seed)
        return partial(add_gaussian_noise, level_frac=value, rng=rng), ""
    if perturbation == "dropout":
        channels = select_dropout_channels(value, seed)
        return partial(apply_channel_mask, channels=channels), ",".join(str(c) for c in channels)
    if perturbation == "amplitude":
        return partial(amplitude_scale, scale=value), ""
    if perturbation == "temporal_shift":
        return partial(temporal_shift, shift_samples=value), ""
    if perturbation == "single_channel":
        return partial(apply_channel_mask, channels=[int(value)]), str(int(value))
    if perturbation == "channel_gain":
        return partial(channel_gain, gains=torch.from_numpy(sample_channel_gains(value, seed))), ""
    if perturbation == "combined":
        # value is a list of (perturbation, value) pairs, applied in that
        # order, all with the same seed, e.g. [("dropout", 2), ("noise", 0.3)].
        fns, dropped = [], ""
        for name, v in value:
            fn, d = make_perturbation(name, v, seed)
            fns.append(fn)
            dropped = dropped or d
        return compose(*fns), dropped
    raise ValueError(f"Unknown perturbation {perturbation!r}")
