"""Surface code circuits and sampling of shots.

The networks and MWPM use the circuits of this module, so both have the same physical
errors.

These circuits are the ones of regime A, with the same depolarising error rate for all the
gates, resets and measurements. MWPM is close to optimal in this case, and it is used as the
control. Regime B is in noise.py.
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
    """Memory experiment of the rotated surface code with uniform circuit-level noise.

    The four noise channels have the same rate. With only `after_clifford_depolarization`,
    the measurements and resets would not have errors and the problem would be easier.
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
    """The number of rounds is equal to the distance, which is common in memory experiments."""
    return [Config(d, d, p) for d in DISTANCES for p in ERROR_RATES]


def sample(cfg: Config, shots: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (detection_events, observable_flips).

    detection_events is a boolean array of shape [shots, num_detectors]. The detectors are
    ordered by round, and `to_time_series` separates the rounds. observable_flips has the
    shape [shots, num_observables]. A memory experiment has one observable, which is the
    label.
    """
    circuit = build_circuit(cfg)
    sampler = circuit.compile_detector_sampler(seed=seed)
    dets, obs = sampler.sample(shots=shots, separate_observables=True)
    return dets, obs


def detector_rounds(cfg: Config) -> list[list[int]]:
    """Indices of the detectors in each round, from the coordinates of stim.

    The rounds do not have the same size. The first one only has the Z stabilisers and the
    last one comes from the measurement of the data qubits, so both have half the detectors
    of the other rounds. The sizes are 4, 8, 8, 4 for d=3 and 12, 24, 24, 24, 24, 12 for
    d=5.

    In both cases the total number of detectors can be divided by the number of rounds. A
    direct reshape would therefore not give an error, but the rounds would be mixed.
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
    """Position (x, y) of each detector, and the relation of the detectors of each round to
    these positions.

    The first and last rounds have fewer detectors, so the same index can correspond to a
    different stabiliser in two rounds. A recurrent model that keeps its state by index
    would mix them.

    Returns:
        canonical: sorted list of all the positions (x, y).
        slot_to_canonical: one array per round. slot_to_canonical[t][j] is the index in
            `canonical` of detector j of round t, with the order of `detector_rounds` and
            `to_time_series`.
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
    """`detector_coordinate_index` with the shape [time, width] of `to_time_series`.

    The padded slots have the index 0. They should only be used together with the mask.

    Returns:
        slots: int64 [time, width], index of the position of each slot.
        n_canonical: number of different positions, which is the size of the recurrent state.
    """
    canonical, slot_to_canonical = detector_coordinate_index(cfg, circuit)
    groups = detector_rounds(cfg)
    width = max(len(g) for g in groups)
    slots = np.zeros((len(groups), width), dtype=np.int64)
    for t, mapping in enumerate(slot_to_canonical):
        slots[t, : len(mapping)] = mapping
    return slots, len(canonical)


def to_time_series(dets: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Reshape the detection events into [shots, time, width] and return a mask.

    The shorter rounds are padded with zeros. The mask has the shape [time, width] and
    distinguishes a padded slot from a detector without an event.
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
        # The padded slots should be zero, and the mask should include all the detectors.
        assert series[:, mask == 0].sum() == 0, "padded slots contain data"
        assert mask.sum() == circuit.num_detectors, "mask does not cover all detectors"
        assert series.sum() == dets.sum(), "reshape lost or duplicated detection events"
