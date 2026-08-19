"""Regime B: the actual experiment.

Three decoders on identical shots from a noise model that departs from what matching
assumes:

1. **MWPM, true model.** Given the detector error model of the circuit that actually
   generated the data. This is the generous baseline and the honest upper bound on
   matching. On real hardware you never have this, because it presumes perfect noise
   characterisation.
2. **MWPM, mis-specified model.** Given the uniform detector error model, while the data
   comes from the correlated circuit. This is the realistic baseline: you calibrate a noise
   model, it is wrong in the usual ways, and you decode with it anyway.
3. **Neural decoder.** Learns from the data, so it is never told any noise model at all.

The interesting quantity is how each gap moves as noise departs from the matching model.
Total noise is held constant across settings by the calibration in `noise.py`, so any change
is attributable to structure rather than amount.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pymatching
import stim
import torch

sys.path.insert(0, str(Path(__file__).parent))
from baseline import wilson_interval  # noqa: E402
from circuits import Config, build_circuit, padded_coordinate_slots  # noqa: E402
from dataset import TEST_SEED, detector_graph, make_dataset  # noqa: E402
from models import ARCHITECTURES  # noqa: E402
from noise import SWEEP, NoiseB, calibrated_circuit  # noqa: E402
from train import pick_device, train_one  # noqa: E402
import train as trainmod  # noqa: E402

RUNS = Path(__file__).resolve().parent.parent / "runs"

DISTANCES = (3, 5)
P = 0.003
N_TRAIN = int(os.environ.get("QEC_N_TRAIN", 120_000))
N_VAL = int(os.environ.get("QEC_N_VAL", 30_000))
N_TEST = int(os.environ.get("QEC_N_TEST", 300_000))
EPOCHS = int(os.environ.get("QEC_EPOCHS", 8))


def mwpm_errors(dem: stim.DetectorErrorModel, dets: np.ndarray, obs: np.ndarray) -> int:
    """Decode with matching and count logical errors.

    `dets` must be the flat detector array, not the reshaped time series, because pymatching
    expects stim's native detector ordering.
    """
    matching = pymatching.Matching.from_detector_error_model(dem)
    predicted = matching.decode_batch(dets)
    return int((predicted[:, 0].astype(np.uint8) != obs.astype(np.uint8)).sum())


def flat_shots(circuit: stim.Circuit, shots: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    dets, obs = circuit.compile_detector_sampler(seed=seed).sample(
        shots=shots, separate_observables=True
    )
    return dets, obs[:, 0]


def main(architectures: list[str] | None = None) -> None:
    """`architectures` restricts which decoders get (re)trained this run. Existing rows for
    decoders not in this list are kept as-is rather than retrained - added when the
    transformer decoder joined the other three, so its 12 new runs don't force redoing 36
    already-good ones."""
    trainmod.N_TRAIN, trainmod.N_VAL, trainmod.N_TEST = N_TRAIN, N_VAL, N_TEST
    trainmod.EPOCHS = EPOCHS
    device = pick_device()
    architectures = architectures if architectures is not None else list(ARCHITECTURES)

    out_path = RUNS / "regime_b.json"
    rows: list[dict] = json.loads(out_path.read_text()) if out_path.exists() else []
    have = {(r["d"], r["noise"], r["decoder"]) for r in rows}

    for d in DISTANCES:
        cfg = Config(d, d, P)
        uniform_dem = build_circuit(cfg).detector_error_model(decompose_errors=True)

        for noise in SWEEP:
            circuit, scale = calibrated_circuit(cfg, noise)
            true_dem = circuit.detector_error_model(decompose_errors=True)

            dets, obs = flat_shots(circuit, N_TEST, seed=TEST_SEED)
            trivial = int(obs.sum())

            e_true = mwpm_errors(true_dem, dets, obs)
            e_mis = mwpm_errors(uniform_dem, dets, obs)

            for label, errors in (("mwpm_true", e_true), ("mwpm_misspecified", e_mis),
                                  ("trivial", trivial)):
                if (d, noise.label, label) in have:
                    continue
                lo, hi = wilson_interval(errors, N_TEST)
                rows.append({
                    "decoder": label, "d": d, "p": P, "noise": noise.label,
                    "spread": noise.spread, "crosstalk": noise.crosstalk, "scale": scale,
                    "shots": N_TEST, "errors": errors, "logical_error_rate": errors / N_TEST,
                    "ci_low": lo, "ci_high": hi,
                })
                have.add((d, noise.label, label))

            print(f"d{d} {noise.label:>16}  scale {scale:.3f}  "
                  f"mwpm_true {e_true / N_TEST:.5f}  mwpm_mis {e_mis / N_TEST:.5f}  "
                  f"trivial {trivial / N_TEST:.5f}")

            pending = [n for n in architectures if (d, noise.label, n) not in have]
            if not pending:
                print("     (all decoders already recorded, skipped)")
                print()
                continue

            tr, va, te = make_dataset(cfg, N_TRAIN, N_VAL, N_TEST, circuit)
            adj = torch.from_numpy(detector_graph(cfg, circuit)).to(device)
            slots, n_canonical = padded_coordinate_slots(cfg, circuit)
            coord_slots = torch.from_numpy(slots).to(device)
            for name in pending:
                r = train_one(name, cfg, noise.label, tr, va, te, adj, device,
                               coord_slots=coord_slots, n_canonical=n_canonical)
                rows.append({
                    "decoder": name, "d": d, "p": P, "noise": noise.label,
                    "spread": noise.spread, "crosstalk": noise.crosstalk, "scale": scale,
                    "shots": r.shots, "errors": r.errors,
                    "logical_error_rate": r.logical_error_rate,
                    "ci_low": r.ci_low, "ci_high": r.ci_high,
                })
                have.add((d, noise.label, name))
                print(f"     {name:<8} {r.logical_error_rate:.5f} "
                      f"[{r.ci_low:.5f}, {r.ci_high:.5f}]  {r.train_seconds:>6.1f}s")

            # Free per-experiment arrays and the MPS cache before the next config.
            del tr, va, te, adj
            if device.type == "mps":
                torch.mps.empty_cache()
            elif device.type == "cuda":
                torch.cuda.empty_cache()

            RUNS.mkdir(exist_ok=True)
            out_path.write_text(json.dumps(rows, indent=2))
            print()


if __name__ == "__main__":
    archs = os.environ["QEC_ARCHS"].split(",") if "QEC_ARCHS" in os.environ else None
    main(archs)
