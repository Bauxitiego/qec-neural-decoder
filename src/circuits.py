"""Surface code circuit generation and shot sampling.

Milestone 1. Everything downstream reads its circuits from here so that the neural decoder
and the matching baseline are provably looking at the same physics.

Regime A only at this stage: uniform circuit-level depolarising noise, the same rate on
every gate, reset and measurement. This is the control regime, and it is deliberately the
one where MWPM is near-optimal. Regime B (per-qubit spread plus correlated errors) arrives
at milestone 7, after the pipeline is proven.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import stim

DISTANCES = (3, 5)
ERROR_RATES = (0.001, 0.003, 0.005, 0.010)
CODE_TASK = "surface_code:rotated_memory_z"


@dataclass(frozen=True)
class Config:
    distance: int
    rounds: int
    p: float

    @property
    def label(self) -> str:
        return f"d{self.distance}_r{self.rounds}_p{self.p:g}"


def build_circuit(cfg: Config) -> stim.Circuit:
    """Rotated surface code memory experiment under uniform circuit-level noise.

    All four noise channels get the same rate. Setting only `after_clifford_depolarization`
    would leave measurement and reset noiseless, which quietly turns this into a much easier
    problem than the one the field reports on.
    """
    return stim.Circuit.generated(
        CODE_TASK,
        distance=cfg.distance,
        rounds=cfg.rounds,
        after_clifford_depolarization=cfg.p,
        after_reset_flip_probability=cfg.p,
        before_measure_flip_probability=cfg.p,
        before_round_data_depolarization=cfg.p,
    )


def standard_configs() -> list[Config]:
    """Rounds = distance, the usual convention for memory experiments."""
    return [Config(d, d, p) for d in DISTANCES for p in ERROR_RATES]


def sample(cfg: Config, shots: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (detection_events, observable_flips).

    detection_events has shape [shots, num_detectors] as bools. Detectors are laid out
    round by round, which `detector_layout` below turns into [rounds, per_round].
    observable_flips has shape [shots, num_observables]; for a memory experiment that is
    one column, and it is the supervised target.
    """
    circuit = build_circuit(cfg)
    sampler = circuit.compile_detector_sampler(seed=seed)
    dets, obs = sampler.sample(shots=shots, separate_observables=True)
    return dets, obs


def detector_rounds(cfg: Config) -> list[list[int]]:
    """Detector indices grouped by time step, read from stim's detector coordinates.

    Do not assume a uniform reshape. The rounds are **ragged**: the first time step carries
    only the Z stabilisers and the last comes from the data qubit measurements, so both are
    half the width of the middle rounds. For d=3 the widths are 4, 8, 8, 4 and for d=5 they
    are 12, 24, 24, 24, 24, 12.

    Both of those totals happen to divide evenly by the number of time steps, so an
    even-division reshape passes a shape check and still scrambles the time axis. The only
    safe source of truth is the coordinates themselves.
    """
    circuit = build_circuit(cfg)
    coords = circuit.get_detector_coordinates()
    if len(coords) != circuit.num_detectors:
        raise ValueError(f"{cfg.label}: missing detector coordinates")

    by_time: dict[float, list[int]] = {}
    for index, coord in coords.items():
        by_time.setdefault(coord[-1], []).append(index)

    groups = [sorted(by_time[t]) for t in sorted(by_time)]
    if sum(len(g) for g in groups) != circuit.num_detectors:
        raise ValueError(f"{cfg.label}: detector grouping lost or duplicated indices")
    if len(groups) != cfg.rounds + 1:
        raise ValueError(
            f"{cfg.label}: expected {cfg.rounds + 1} time steps, found {len(groups)}"
        )
    return groups


def detector_coordinate_index(
    cfg: Config, circuit: stim.Circuit | None = None
) -> tuple[list[tuple[float, float]], list[np.ndarray]]:
    """Physical (x, y) identity for every detector slot, and each round's mapping onto it.

    Padded array position does not mean the same physical stabiliser across rounds: the
    first and last rounds carry fewer detectors than the middle ones (Z-stabilisers only,
    then data-qubit measurements), so local index 0 in round 0 and local index 0 in round 1
    can land on, and do land on, different physical locations. Anything that carries
    recurrent state across rounds by array index rather than by (x, y) would silently merge
    two unrelated stabilisers' histories right at that boundary. Checked directly against
    stim's own detector coordinates before relying on this, not assumed.

    Returns:
        canonical: sorted list of every distinct (x, y) that appears in any round.
        slot_to_canonical: one array per round; slot_to_canonical[t][j] is the index into
            `canonical` for the j-th (sorted) detector in round t, matching the same
            per-round ordering `detector_rounds` and `to_time_series` use.
    """
    circuit = circuit if circuit is not None else build_circuit(cfg)
    coords = circuit.get_detector_coordinates()
    groups = detector_rounds(cfg)

    canonical = sorted({(coords[d][0], coords[d][1]) for g in groups for d in g})
    index_of = {xy: i for i, xy in enumerate(canonical)}

    slot_to_canonical = [
        np.array([index_of[(coords[d][0], coords[d][1])] for d in g], dtype=np.int64)
        for g in groups
    ]
    return canonical, slot_to_canonical


def padded_coordinate_slots(cfg: Config, circuit: stim.Circuit | None = None) -> tuple[np.ndarray, int]:
    """`detector_coordinate_index`, reshaped to the same [time, width] padding convention
    `to_time_series` uses, so a model can index it with the tensors it already receives.

    Padded slots get canonical index 0 - never trusted on its own, only ever read where the
    existing `mask` says the slot is real, same as every other padded-but-present value in
    this pipeline.

    Returns:
        slots: int64 [time, width], slots[t, j] is the canonical physical-location index for
            padded position (t, j).
        n_canonical: number of distinct physical locations, i.e. the recurrent state width a
            model indexed by this should allocate.
    """
    canonical, slot_to_canonical = detector_coordinate_index(cfg, circuit)
    groups = detector_rounds(cfg)
    width = max(len(g) for g in groups)
    slots = np.zeros((len(groups), width), dtype=np.int64)
    for t, mapping in enumerate(slot_to_canonical):
        slots[t, : len(mapping)] = mapping
    return slots, len(canonical)


def to_time_series(dets: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Reshape flat detection events into [shots, time, width], zero-padded, plus a mask.

    Ragged rounds are right-padded to the widest round. The mask is [time, width] and marks
    which slots are real detectors, so the model can tell a padded zero from an observed
    no-detection. Without it, padding is indistinguishable from a quiet detector.
    """
    groups = detector_rounds(cfg)
    steps = len(groups)
    width = max(len(g) for g in groups)

    out = np.zeros((dets.shape[0], steps, width), dtype=np.uint8)
    mask = np.zeros((steps, width), dtype=np.uint8)
    for t, indices in enumerate(groups):
        out[:, t, : len(indices)] = dets[:, indices]
        mask[t, : len(indices)] = 1
    return out, mask


if __name__ == "__main__":
    print(f"{'config':>18} {'dets':>5} {'obs':>4}  {'round widths':>26}  {'tensor':>12}  {'flip':>7}")
    print("-" * 86)
    for cfg in standard_configs():
        circuit = build_circuit(cfg)
        groups = detector_rounds(cfg)
        dets, obs = sample(cfg, shots=20_000, seed=1)
        series, mask = to_time_series(dets, cfg)

        widths = ",".join(str(len(g)) for g in groups)
        print(
            f"{cfg.label:>18} {circuit.num_detectors:>5} {circuit.num_observables:>4}  "
            f"{widths:>26}  {str(tuple(series.shape[1:])):>12}  {obs[:, 0].mean():>7.4f}"
        )

        assert dets.shape == (20_000, circuit.num_detectors)
        assert series.shape == (20_000, len(groups), max(len(g) for g in groups))
        # Padding must never carry signal, and the mask must account for every detector.
        assert series[:, mask == 0].sum() == 0, "padded slots contain data"
        assert mask.sum() == circuit.num_detectors, "mask does not cover all detectors"
        assert series.sum() == dets.sum(), "reshape lost or duplicated detection events"
