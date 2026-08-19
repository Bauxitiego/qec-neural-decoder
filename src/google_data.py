"""Real device data from Google Quantum AI's 2023 surface code experiment.

Everything else in this project is simulated. This module is the reality check: the same
architectures, evaluated on syndromes measured on the Sycamore processor, where the noise is
whatever the hardware actually does rather than whatever the noise model says it does.

Source: https://zenodo.org/records/6804040, CC-BY-4.0, released alongside "Suppressing
quantum errors by scaling a surface code logical qubit", Nature 614, 676-681 (2023).

Download and extract with `scripts/get_google_data.sh`. The archive is 301MB.

The release does most of the work already. Each experiment directory ships pre-computed
detection events, ground-truth observable flips, the noisy circuit, and predictions from
Google's own decoders. That means the baseline is theirs, not a reimplementation of theirs,
which removes the most likely way a comparison like this goes wrong.

Two things differ from the simulated setup and both matter:

- **25 rounds, not 3 or 5.** Real memory experiments run many rounds to expose the error
  rate per round. Detector counts are correspondingly larger.
- **One fixed noise realisation.** There is no `p` to sweep. The device has the error rates
  it has, so this is a single point, not a curve.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import stim

DATA = Path(__file__).resolve().parent.parent / "data" / "google"


@dataclass(frozen=True)
class Experiment:
    directory: Path
    distance: int
    rounds: int
    basis: str
    shots: int
    detectors: int

    @property
    def label(self) -> str:
        return f"google_d{self.distance}_r{self.rounds}_b{self.basis}"


def _properties(directory: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in (directory / "properties.yml").read_text().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            out[key.strip()] = value.strip()
    return out


def available(basis: str = "Z") -> list[Experiment]:
    """Surface code memory experiments in the requested basis, sorted by distance then rounds.

    Basis Z corresponds to the `rotated_memory_z` circuits used throughout this project, so
    it is the like-for-like comparison. The d=3 experiments were run at four different
    positions on the chip; all are kept, since spread across them is itself informative
    about how device-specific a learned decoder becomes.
    """
    experiments = []
    for directory in sorted(DATA.glob(f"surface_code_b{basis}_d*_r*_center_*")):
        if not (directory / "detection_events.b8").exists():
            continue
        p = _properties(directory)
        experiments.append(
            Experiment(
                directory=directory,
                distance=int(p["distance"]),
                rounds=int(p["rounds"]),
                basis=p["basis"],
                shots=int(p["shots"]),
                detectors=int(p["circuit_detectors"]),
            )
        )
    return sorted(experiments, key=lambda e: (e.distance, e.rounds, e.directory.name))


def load(exp: Experiment) -> tuple[np.ndarray, np.ndarray]:
    """Detection events [shots, detectors] and observable flips [shots], both uint8."""
    dets = stim.read_shot_data_file(
        path=str(exp.directory / "detection_events.b8"),
        format="b8",
        num_detectors=exp.detectors,
        num_observables=0,
    ).astype(np.uint8)

    obs = np.array(
        [int(line) for line in (exp.directory / "obs_flips_actual.01").read_text().split()],
        dtype=np.uint8,
    )

    if dets.shape[0] != obs.shape[0]:
        raise ValueError(f"{exp.label}: {dets.shape[0]} detection shots vs {obs.shape[0]} labels")
    if dets.shape[0] != exp.shots:
        raise ValueError(f"{exp.label}: expected {exp.shots} shots, read {dets.shape[0]}")
    return dets, obs


def reference_decoders(
    exp: Experiment, truth: np.ndarray, indices: np.ndarray | None = None
) -> dict[str, tuple[int, int]]:
    """(errors, shots) for the decoders Google shipped predictions for.

    These are the published baselines computed from the published predictions, so no
    reimplementation sits between this project and the number it is compared against.

    `indices` restricts scoring to a subset of shots and **should always be the neural
    decoder's test split**. Google's predictions cover all 50,000 shots, including the ones
    a network trains on, so scoring the baselines over everything while scoring the network
    on a holdout compares two different shot sets. Counts are returned rather than rates so
    the caller can compute a confidence interval from the real denominator.
    """
    out: dict[str, tuple[int, int]] = {}
    for name, filename in (
        ("pymatching", "obs_flips_predicted_by_pymatching.01"),
        ("correlated_matching", "obs_flips_predicted_by_correlated_matching.01"),
        ("tensor_network", "obs_flips_predicted_by_tensor_network_contraction.01"),
    ):
        path = exp.directory / filename
        if not path.exists():
            continue
        pred = np.array([int(x) for x in path.read_text().split()], dtype=np.uint8)
        if pred.shape != truth.shape:
            raise ValueError(f"{exp.label}: {name} has {pred.shape} predictions, expected {truth.shape}")
        if indices is not None:
            pred, ref = pred[indices], truth[indices]
        else:
            ref = truth
        out[name] = (int((pred != ref).sum()), int(ref.size))
    return out


def detector_rounds(exp: Experiment) -> list[list[int]]:
    """Detector indices grouped by time step, read from Google's own circuit file.

    Their rounds are ragged in the same way the simulated ones are: the first time step
    carries only the stabilisers of the memory basis and the last comes from the data qubit
    measurements, so both are half the width of the middle rounds. A distance-3, 5-round
    experiment has widths 4, 8, 8, 8, 8, 4 for 40 detectors total.

    An even-division reshape is therefore wrong, and worse, it is wrong *quietly* for the
    subset of round counts where the total happens to divide. The coordinates are the only
    safe source of truth.
    """
    circuit = stim.Circuit.from_file(exp.directory / "circuit_noisy.stim")
    coords = circuit.get_detector_coordinates()
    if len(coords) != exp.detectors:
        raise ValueError(f"{exp.label}: circuit has {len(coords)} detectors, properties say {exp.detectors}")

    by_time: dict[float, list[int]] = {}
    for index, coord in coords.items():
        by_time.setdefault(coord[-1], []).append(index)

    groups = [sorted(by_time[t]) for t in sorted(by_time)]
    if sum(len(g) for g in groups) != exp.detectors:
        raise ValueError(f"{exp.label}: grouping lost or duplicated detectors")
    return groups


def padded_coordinate_slots(exp: Experiment) -> tuple[np.ndarray, int]:
    """Same purpose as circuits.padded_coordinate_slots, for real device data: a [time,
    width] array of canonical physical-location indices per padded slot, plus the count of
    distinct physical locations. Real Sycamore experiments run 25 rounds, so the width
    change between the short first/last rounds and the many repeated middle rounds is the
    same hazard the simulated pipeline has, just spread over more rounds - the fix is
    identical, index recurrent state by (x, y), not by array position."""
    circuit = stim.Circuit.from_file(exp.directory / "circuit_noisy.stim")
    coords = circuit.get_detector_coordinates()
    groups = detector_rounds(exp)

    canonical = sorted({(coords[d][0], coords[d][1]) for g in groups for d in g})
    index_of = {xy: i for i, xy in enumerate(canonical)}

    width = max(len(g) for g in groups)
    slots = np.zeros((len(groups), width), dtype=np.int64)
    for t, g in enumerate(groups):
        for j, d in enumerate(g):
            slots[t, j] = index_of[(coords[d][0], coords[d][1])]
    return slots, len(canonical)


def to_time_series(dets: np.ndarray, exp: Experiment) -> tuple[np.ndarray, np.ndarray]:
    """Reshape into [shots, time, width], zero-padded, plus a mask. Same contract as the
    simulated pipeline, so the identical model code runs on both."""
    groups = detector_rounds(exp)
    steps = len(groups)
    width = max(len(g) for g in groups)

    series = np.zeros((dets.shape[0], steps, width), dtype=np.uint8)
    mask = np.zeros((steps, width), dtype=np.uint8)
    for t, indices in enumerate(groups):
        series[:, t, : len(indices)] = dets[:, indices]
        mask[t, : len(indices)] = 1

    if series.sum() != dets.sum():
        raise ValueError(f"{exp.label}: reshape lost or duplicated detection events")
    if series[:, mask == 0].sum() != 0:
        raise ValueError(f"{exp.label}: padded slots carry signal")
    return series, mask


if __name__ == "__main__":
    exps = available("Z")
    if not exps:
        raise SystemExit(f"no data found under {DATA}. Run scripts/get_google_data.sh first.")

    print(f"{len(exps)} basis-Z surface code experiments\n")
    print(f"{'experiment':>34} {'d':>2} {'rounds':>7} {'shots':>7} {'dets':>5} "
          f"{'trivial':>8} {'pymatch':>8} {'corr':>8} {'tensor':>8}")
    print("-" * 100)
    for exp in exps:
        if exp.rounds not in (1, 5, 25) or (exp.distance == 3 and "center_5_5" not in exp.directory.name and exp.rounds != 25):
            continue
        dets, obs = load(exp)
        series, _ = to_time_series(dets, exp)
        # reference_decoders returns (errors, shots) so callers can build a confidence
        # interval from the real denominator. Rates are derived here for display only.
        refs = {k: err / n for k, (err, n) in reference_decoders(exp, obs).items()}

        def rate(name: str) -> str:
            return f"{refs[name]:>8.4f}" if name in refs else f"{'--':>8}"

        print(
            f"{exp.directory.name:>34} {exp.distance:>2} {exp.rounds:>7} {exp.shots:>7,} "
            f"{exp.detectors:>5} {obs.mean():>8.4f} "
            f"{rate('pymatching')} {rate('correlated_matching')} {rate('tensor_network')}"
        )
