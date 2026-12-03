"""Operator tests: no dataset, checkpoints or emg2pose needed."""
import numpy as np
import pytest
import torch

from emg_robust import perturbations as P


@pytest.fixture
def emg():
    g = torch.Generator().manual_seed(0)
    return torch.randn(3, 16, 2000, generator=g)


@pytest.mark.parametrize("name,value,seed", [
    ("noise", 0.3, 1), ("dropout", 2, 1), ("amplitude", 0.5, None), ("temporal_shift", 100, None),
    ("single_channel", 5, None), ("channel_gain", 0.25, 1), ("combined", [("dropout", 2), ("noise", 0.3)], 1),
])
def test_same_seed_same_output(emg, name, value, seed):
    f1, d1 = P.make_perturbation(name, value, seed)
    f2, d2 = P.make_perturbation(name, value, seed)
    assert d1 == d2
    assert torch.equal(f1(emg), f2(emg))


@pytest.mark.parametrize("name,value,seed", [
    ("noise", 0.0, 0), ("amplitude", 1.0, None), ("temporal_shift", 0, None), ("channel_gain", 1.0, 0),
])
def test_severity_zero_is_identity(emg, name, value, seed):
    fn, _ = P.make_perturbation(name, value, seed)
    assert torch.allclose(fn(emg), emg)


def test_inputs_not_modified_in_place(emg):
    before = emg.clone()
    for name, value, seed in [("dropout", 4, 0), ("temporal_shift", 50, None), ("single_channel", 3, None)]:
        P.make_perturbation(name, value, seed)[0](emg)
    assert torch.equal(emg, before)


def test_dropout_selection_unchanged_from_paper():
    # the channel sets recorded in the paper's CSVs (mild level, seeds 0 and 2 collide on 13)
    assert P.select_dropout_channels(1, 0) == [13]
    assert P.select_dropout_channels(1, 2) == [13]


def test_distinct_dropout_sets():
    sets = P.select_distinct_dropout_sets(1, range(5))
    assert len({tuple(c) for c in sets.values()}) == 5
    assert sets[0] == P.select_dropout_channels(1, 0)  # non-colliding seeds keep their set
    with pytest.raises(ValueError):
        P.select_distinct_dropout_sets(1, range(17))


def test_single_channel_zeroes_only_that_channel(emg):
    out = P.make_perturbation("single_channel", 7, None)[0](emg)
    assert torch.all(out[:, 7] == 0)
    keep = [c for c in range(16) if c != 7]
    assert torch.equal(out[:, keep], emg[:, keep])


def test_channel_gain_range_and_uniform_case(emg):
    g = P.sample_channel_gains(0.25, 0)
    assert g.shape == (16,) and np.all((g >= 0.25) & (g <= 1.0))
    assert torch.allclose(P.channel_gain(emg, np.full(16, 0.5, np.float32)), P.amplitude_scale(emg, 0.5))


def test_combined_equals_manual_composition(emg):
    fn, dropped = P.make_perturbation("combined", [("dropout", 2), ("noise", 0.3)], 3)
    mask, d = P.make_perturbation("dropout", 2, 3)
    noise, _ = P.make_perturbation("noise", 0.3, 3)
    assert dropped == d
    assert torch.equal(fn(emg), noise(mask(emg)))


def test_temporal_shift_delays_and_zero_pads(emg):
    out = P.temporal_shift(emg, 10)
    assert torch.all(out[:, :, :10] == 0)
    assert torch.equal(out[:, :, 10:], emg[:, :, :-10])
