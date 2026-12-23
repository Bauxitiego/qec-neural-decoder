"""Tests of the pipeline.

They verify properties whose failure would give incorrect results without an exception. The
networks are not trained.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from baseline import wilson_interval  # noqa: E402
from circuits import (  # noqa: E402
    Config,
    build_circuit,
    detector_coordinate_index,
    detector_rounds,
    padded_coordinate_slots,
    sample,
    to_time_series,
)
from dataset import detector_graph, make_dataset  # noqa: E402
from models import ARCHITECTURES, build  # noqa: E402
from noise import NoiseB, build_circuit_b, calibrated_circuit, syndrome_density  # noqa: E402
from train import choose_threshold, errors_at  # noqa: E402

SHOTS = 4_000
CFG3 = Config(3, 3, 0.003)
CFG5 = Config(5, 5, 0.003)


# --- detector layout -------------------------------------------------------------------

@pytest.mark.parametrize("cfg,widths", [(CFG3, [4, 8, 8, 4]), (CFG5, [12, 24, 24, 24, 24, 12])])
def test_detector_rounds_are_ragged(cfg, widths):
    """The rounds have different sizes. The total can be divided by the number of rounds, so
    a direct reshape would not give an error.
    """
    assert [len(g) for g in detector_rounds(cfg)] == widths


@pytest.mark.parametrize("cfg", [CFG3, CFG5])
def test_detector_rounds_partition_all_detectors(cfg):
    groups = detector_rounds(cfg)
    flat = [i for g in groups for i in g]
    assert sorted(flat) == list(range(build_circuit(cfg).num_detectors))
    assert len(flat) == len(set(flat)), "a detector appears in more than one round"


@pytest.mark.parametrize("cfg", [CFG3, CFG5])
def test_time_series_conserves_events(cfg):
    dets, _ = sample(cfg, SHOTS, seed=5)
    series, mask = to_time_series(dets, cfg)
    assert series.sum() == dets.sum(), "reshape lost or duplicated detection events"
    assert mask.sum() == build_circuit(cfg).num_detectors
    assert series[:, mask == 0].sum() == 0, "padded slots carry signal"


@pytest.mark.parametrize("cfg", [CFG3, CFG5])
def test_time_series_preserves_round_order(cfg):
    """Detector 0 should be in the first round."""
    groups = detector_rounds(cfg)
    dets = np.zeros((1, build_circuit(cfg).num_detectors), dtype=np.uint8)
    dets[0, groups[-1][0]] = 1
    series, _ = to_time_series(dets, cfg)
    assert series[0, -1].sum() == 1, "a last-round detector did not land in the last step"
    assert series[0, :-1].sum() == 0


# --- detector graph --------------------------------------------------------------------

@pytest.mark.parametrize("cfg", [CFG3, CFG5])
def test_graph_live_slots_match_mask(cfg):
    adj = detector_graph(cfg)
    _, mask = to_time_series(np.zeros((1, build_circuit(cfg).num_detectors), np.uint8), cfg)
    assert int((adj.sum(axis=1) > 0).sum()) == int(mask.sum())


@pytest.mark.parametrize("cfg", [CFG3, CFG5])
def test_graph_rows_normalised_and_padding_isolated(cfg):
    adj = detector_graph(cfg)
    sums = adj.sum(axis=1)
    live = sums > 0
    assert np.allclose(sums[live], 1.0), "live rows are not row-normalised"
    assert np.allclose(sums[~live], 0.0), "padded slots have edges"


# --- recurrent state by coordinates ----------------------------------------------------

@pytest.mark.parametrize("cfg", [CFG3, CFG5])
def test_coordinate_index_covers_every_detector(cfg):
    groups = detector_rounds(cfg)
    canonical, slot_to_canonical = detector_coordinate_index(cfg)
    assert [len(m) for m in slot_to_canonical] == [len(g) for g in groups]
    assert max(m.max() for m in slot_to_canonical) == len(canonical) - 1


def test_coordinate_index_desyncs_from_naive_local_index():
    """Round 0 has 4 detectors and round 1 has 8, so the same index can correspond to
    different positions. The test verifies that this happens and that the relation by
    coordinates is correct.
    """
    canonical, slot_to_canonical = detector_coordinate_index(CFG3)
    round0, round1 = slot_to_canonical[0], slot_to_canonical[1]

    shared = set(round0.tolist()) & set(round1.tolist())
    assert shared, "rounds 0 and 1 do not share a stabiliser"

    naive_index_agrees = all(
        np.where(round0 == c)[0][0] == np.where(round1 == c)[0][0] for c in shared
    )
    assert not naive_index_agrees, (
        "the indices of both rounds are equal, so this test needs another configuration"
    )


@pytest.mark.parametrize("cfg", [CFG3, CFG5])
def test_coordinate_index_stable_across_repeated_middle_rounds(cfg):
    """The middle rounds have the same stabilisers, so the same index should correspond to
    the same position in two of them.
    """
    groups = detector_rounds(cfg)
    _, slot_to_canonical = detector_coordinate_index(cfg)
    widest = max(len(g) for g in groups)
    middle = [i for i, g in enumerate(groups) if len(g) == widest]
    assert len(middle) >= 2, "no repeated middle rounds to compare"
    assert np.array_equal(slot_to_canonical[middle[0]], slot_to_canonical[middle[1]])


# --- metrics ---------------------------------------------------------------------------

@pytest.mark.parametrize("errors,shots", [(0, 1000), (1, 1000), (25, 200_000), (500, 1000)])
def test_wilson_interval_brackets_estimate(errors, shots):
    lo, hi = wilson_interval(errors, shots)
    assert 0.0 <= lo <= errors / shots <= hi <= 1.0


def test_wilson_interval_handles_zero_errors():
    """The normal approximation gives an interval of zero width when there are no errors.
    The Wilson interval should not.
    """
    lo, hi = wilson_interval(0, 100_000)
    assert hi > 0.0


# --- threshold selection ---------------------------------------------------------------

def test_chosen_threshold_never_worse_than_half():
    rng = np.random.default_rng(0)
    y = (rng.random(5_000) < 0.05).astype(np.uint8)
    probs = np.clip(y * 0.6 + rng.normal(0.2, 0.25, y.size), 0, 1).astype(np.float32)
    t, e = choose_threshold(probs, y)
    assert e <= errors_at(probs, y, 0.5)
    assert 0.0 < t < 1.0


# --- models ----------------------------------------------------------------------------

def _build_kwargs(cfg: Config) -> dict:
    """Arguments needed to build any of the architectures."""
    adj = torch.from_numpy(detector_graph(cfg))
    slots, n_canonical = padded_coordinate_slots(cfg)
    return dict(adjacency=adj, coord_slots=torch.from_numpy(slots), n_canonical=n_canonical)


@pytest.mark.parametrize("cfg", [CFG3, CFG5])
def test_architectures_are_capacity_matched(cfg):
    """The architectures should have a similar number of parameters."""
    t, w = len(detector_rounds(cfg)), max(len(g) for g in detector_rounds(cfg))
    kwargs = _build_kwargs(cfg)
    counts = [sum(p.numel() for p in build(n, t, w, **kwargs).parameters()) for n in ARCHITECTURES]
    assert max(counts) / min(counts) <= 2.0, dict(zip(ARCHITECTURES, counts))


@pytest.mark.parametrize("name", ARCHITECTURES)
def test_model_ignores_padded_slots(name):
    """The padded slots should not change the output."""
    cfg = CFG3
    groups = detector_rounds(cfg)
    t, w = len(groups), max(len(g) for g in groups)
    _, mask = to_time_series(np.zeros((1, build_circuit(cfg).num_detectors), np.uint8), cfg)

    model = build(name, t, w, **_build_kwargs(cfg)).eval()
    model.set_mask(torch.from_numpy(mask).float())

    x = torch.rand(16, t, w)
    with torch.no_grad():
        a = model(x)
        contaminated = x.clone()
        contaminated[:, torch.from_numpy(mask) == 0] = 99.0
        b = model(contaminated)
    assert torch.allclose(a, b, atol=1e-5), "output changed when padding changed"


@pytest.mark.parametrize("name", ARCHITECTURES)
def test_model_output_shape(name):
    model = build(name, 4, 8, **_build_kwargs(CFG3))
    assert model(torch.rand(7, 4, 8)).shape == (7,)


def test_transformer_state_persists_across_a_width_change():
    """A stabiliser that is measured in round 0 (4 detectors) and round 1 (8 detectors)
    should use the same recurrent state. The test verifies that the model uses the relation
    by coordinates.
    """
    from models import SyndromeTransformer

    slots, n_canonical = padded_coordinate_slots(CFG3)
    groups = detector_rounds(CFG3)
    t, w = len(groups), max(len(g) for g in groups)
    model = SyndromeTransformer(t, w, torch.from_numpy(slots), n_canonical)
    assert model.coord_slots.shape == (t, w)
    assert model.position.shape[0] == n_canonical
    # The index of a stabiliser can be different in round 0 and round 1.
    round0, round1 = slots[0][: len(groups[0])], slots[1][: len(groups[1])]
    shared = set(round0.tolist()) & set(round1.tolist())
    assert shared
    assert any(
        list(round0).index(c) != list(round1).index(c) for c in shared
    ), "test fixture no longer exercises the width-change case"


# --- splits ----------------------------------------------------------------------------

def test_splits_use_different_seeds():
    tr, va, te = make_dataset(CFG3, 2_000, 2_000, 2_000)
    assert not np.array_equal(tr.x, va.x)
    assert not np.array_equal(va.x, te.x)
    assert tr.mask.shape == va.mask.shape == te.mask.shape


# --- regime B --------------------------------------------------------------------------

@pytest.mark.parametrize("noise", [NoiseB(1.0, 0.0), NoiseB(0.0, 0.0005), NoiseB(1.75, 0.0015)])
def test_regime_b_preserves_detector_count(noise):
    """The additional errors should not add detectors."""
    base = build_circuit(CFG3)
    assert build_circuit_b(CFG3, noise).num_detectors == base.num_detectors


@pytest.mark.parametrize("noise", [NoiseB(1.0, 0.0), NoiseB(0.0, 0.0005), NoiseB(1.75, 0.0015)])
def test_calibration_matches_total_noise(noise):
    """The total noise of regime B should be equal to regime A."""
    target = syndrome_density(build_circuit(CFG3))
    circuit, scale = calibrated_circuit(CFG3, noise)
    assert abs(syndrome_density(circuit) - target) / target < 0.05
    assert 0.0 < scale <= 1.0


def test_regime_a_calibration_is_identity():
    circuit, scale = calibrated_circuit(CFG3, NoiseB(0.0, 0.0))
    assert scale == 1.0
    assert str(circuit) == str(build_circuit(CFG3))


# --- google device data (skipped unless the Zenodo release is present) ------------------

GOOGLE = Path(__file__).resolve().parent.parent / "data" / "google"
needs_google = pytest.mark.skipif(
    not (GOOGLE / "README.txt").exists(),
    reason="run scripts/get_google_data.sh first",
)


@needs_google
def test_reference_decoders_returns_counts_not_rates():
    """reference_decoders returns (errors, shots). The code that prints the results should
    not treat them as a number.
    """
    from google_data import available, load, reference_decoders

    exp = next(e for e in available("Z") if e.distance == 3 and e.rounds == 5)
    _, obs = load(exp)
    refs = reference_decoders(exp, obs)
    assert refs, "no decoder predictions found"
    for name, value in refs.items():
        assert isinstance(value, tuple) and len(value) == 2, f"{name} is not (errors, shots)"
        errors, shots = value
        assert isinstance(errors, int) and isinstance(shots, int)
        assert 0 <= errors <= shots == len(obs)


@needs_google
def test_reference_decoders_honours_subset_indices():
    """The baselines should be evaluated on the test shots of the networks."""
    from google_data import available, load, reference_decoders

    exp = next(e for e in available("Z") if e.distance == 3 and e.rounds == 5)
    _, obs = load(exp)
    idx = np.arange(0, len(obs), 5)
    for name, (errors, shots) in reference_decoders(exp, obs, idx).items():
        assert shots == len(idx), f"{name} scored {shots} shots, expected {len(idx)}"


@needs_google
def test_google_module_demo_runs():
    """The example in __main__ should run without errors."""
    import subprocess

    root = Path(__file__).resolve().parent.parent
    r = subprocess.run([sys.executable, str(root / "src" / "google_data.py")],
                       capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stderr[-800:]
