"""Training data and graph of the detectors.

The shots are generated with stim in each run. A million shots at distance 5 take less than
a second, so they are not saved. The training, validation and test data use different seeds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import stim

from circuits import Config, build_circuit, detector_rounds, to_time_series

TRAIN_SEED, VAL_SEED, TEST_SEED = 1_000, 2_000, 3_000


@dataclass
class Split:
    x: np.ndarray  # [shots, time, width] uint8
    y: np.ndarray  # [shots] uint8
    mask: np.ndarray  # [time, width] uint8

    def __len__(self) -> int:
        return self.x.shape[0]

    @property
    def flip_rate(self) -> float:
        return float(self.y.mean())


def make_split(
    cfg: Config, shots: int, seed: int, circuit: stim.Circuit | None = None
) -> Split:
    circuit = circuit if circuit is not None else build_circuit(cfg)
    sampler = circuit.compile_detector_sampler(seed=seed)
    dets, obs = sampler.sample(shots=shots, separate_observables=True)
    x, mask = to_time_series(dets, cfg)
    return Split(x=x, y=obs[:, 0].astype(np.uint8), mask=mask)


def make_dataset(
    cfg: Config,
    n_train: int,
    n_val: int,
    n_test: int,
    circuit: stim.Circuit | None = None,
) -> tuple[Split, Split, Split]:
    return (
        make_split(cfg, n_train, TRAIN_SEED, circuit),
        make_split(cfg, n_val, VAL_SEED, circuit),
        make_split(cfg, n_test, TEST_SEED, circuit),
    )


def detector_graph(cfg: Config, circuit: stim.Circuit | None = None) -> np.ndarray:
    """Adjacency matrix of the padded slots, from the detector error model.

    Two detectors are connected when one error mechanism flips both. MWPM uses the same
    graph.

    Returns a float32 matrix [n_slots, n_slots], normalised by row and with self-loops. The
    order of the slots is the one of `to_time_series`, and the padded slots are not
    connected to the others.
    """
    circuit = circuit if circuit is not None else build_circuit(cfg)
    dem = circuit.detector_error_model(decompose_errors=True)

    groups = detector_rounds(cfg)
    width = max(len(g) for g in groups)
    n_slots = len(groups) * width

    # Relation between the index of a detector in stim and its padded slot.
    slot_of: dict[int, int] = {}
    for t, indices in enumerate(groups):
        for j, det in enumerate(indices):
            slot_of[det] = t * width + j

    adj = np.zeros((n_slots, n_slots), dtype=np.float32)

    def add_clique(dets: list[int]) -> None:
        slots = [slot_of[d] for d in dets if d in slot_of]
        for a in slots:
            for b in slots:
                if a != b:
                    adj[a, b] = 1.0

    for instruction in dem.flattened():
        if instruction.type != "error":
            continue
        dets: list[int] = []
        for target in instruction.targets_copy():
            if target.is_relative_detector_id():
                dets.append(target.val)
            elif target.is_separator():
                add_clique(dets)
                dets = []
        add_clique(dets)

    real = np.zeros(n_slots, dtype=bool)
    for t, indices in enumerate(groups):
        real[t * width : t * width + len(indices)] = True
    adj[~real, :] = 0.0
    adj[:, ~real] = 0.0

    adj[np.arange(n_slots), np.arange(n_slots)] = np.where(real, 1.0, 0.0)
    degree = adj.sum(axis=1, keepdims=True)
    np.divide(adj, degree, out=adj, where=degree > 0)
    return adj


if __name__ == "__main__":
    from circuits import DISTANCES

    for d in DISTANCES:
        cfg = Config(d, d, 0.003)
        tr, va, te = make_dataset(cfg, 20_000, 5_000, 5_000)
        adj = detector_graph(cfg)
        real = adj.sum(axis=1) > 0
        print(
            f"{cfg.label:>16}  train {len(tr):>6,} val {len(va):>5,} test {len(te):>5,}  "
            f"x{tr.x.shape[1:]}  flip {tr.flip_rate:.4f}/{va.flip_rate:.4f}/{te.flip_rate:.4f}"
        )
        print(
            f"{'':>16}  graph {adj.shape}, {int(real.sum())} live slots, "
            f"mean degree {(adj > 0).sum(axis=1)[real].mean():.1f}"
        )
        assert tr.x.shape[1:] == va.x.shape[1:] == te.x.shape[1:]
        assert int(real.sum()) == int(tr.mask.sum()), "graph live slots must match mask"
