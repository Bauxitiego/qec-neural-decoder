"""Train the networks with the Sycamore data and compare them with the decoders used by
Google.

The baselines are the predictions published with the data.

The results have the following limitations:

- Each experiment has 50,000 shots in total for training, validation and test, which is
  fewer than in the simulations.
- The data comes from one device, and there is no sweep of the error rate.
- Correlated matching and tensor network contraction are strong baselines. The second one is
  close to optimal for these circuits.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import stim
import torch

sys.path.insert(0, str(Path(__file__).parent))
from baseline import wilson_interval  # noqa: E402
from dataset import Split  # noqa: E402
from google_data import (  # noqa: E402
    available,
    detector_rounds,
    load,
    padded_coordinate_slots,
    reference_decoders,
    to_time_series,
)
from models import ARCHITECTURES, build  # noqa: E402
from train import choose_threshold, errors_at, pick_device, probabilities  # noqa: E402
import train as trainmod  # noqa: E402

RUNS = Path(__file__).resolve().parent.parent / "runs"

TRAIN_FRAC, VAL_FRAC = 0.70, 0.10
ROUNDS = (5, 25)
EPOCHS = 30
SEED = 20260806


def detector_graph(exp) -> np.ndarray:
    """Adjacency matrix of the padded slots, from the detector error model of the device.

    Two detectors are connected when one error mechanism flips both, as in the simulations.
    The noisy circuit is the one published by Google.
    """
    circuit = stim.Circuit.from_file(exp.directory / "circuit_noisy.stim")
    try:
        dem = circuit.detector_error_model(decompose_errors=True)
    except ValueError:
        # Some mechanisms of the device cannot be decomposed into edges for matching. The
        # graph is only used by the GNN, so the model without decomposition is adequate
        # here.
        dem = circuit.detector_error_model(decompose_errors=False)

    groups = detector_rounds(exp)
    width = max(len(g) for g in groups)
    n = len(groups) * width

    slot_of = {det: t * width + j for t, g in enumerate(groups) for j, det in enumerate(g)}
    adj = np.zeros((n, n), dtype=np.float32)

    def add(dets: list[int]) -> None:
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
                add(dets)
                dets = []
        add(dets)

    live = np.zeros(n, dtype=bool)
    for t, g in enumerate(groups):
        live[t * width : t * width + len(g)] = True
    adj[~live, :] = 0.0
    adj[:, ~live] = 0.0
    adj[np.arange(n), np.arange(n)] = np.where(live, 1.0, 0.0)
    degree = adj.sum(axis=1, keepdims=True)
    np.divide(adj, degree, out=adj, where=degree > 0)
    return adj


def split_shots(series: np.ndarray, obs: np.ndarray, mask: np.ndarray):
    """Shuffle the shots with a fixed seed and divide them. They are stored in the order of
    the measurements, and the calibration of the device can change with time.
    """
    rng = np.random.default_rng(SEED)
    order = rng.permutation(series.shape[0])
    n = len(order)
    a, b = int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + VAL_FRAC))
    idx_train, idx_val, idx_test = order[:a], order[a:b], order[b:]
    parts = [Split(x=series[i], y=obs[i], mask=mask) for i in (idx_train, idx_val, idx_test)]
    return parts, idx_test


def main(architectures: list[str] | None = None) -> None:
    """`architectures` selects the networks that are trained in this run. The recorded
    results of the other ones are kept.
    """
    trainmod.EPOCHS = EPOCHS
    device = pick_device()
    architectures = architectures if architectures is not None else list(ARCHITECTURES)

    out_path = RUNS / "google_device.json"
    rows: list[dict] = json.loads(out_path.read_text()) if out_path.exists() else []
    have = {(r["d"], r["rounds"], r["decoder"]) for r in rows}

    chosen = []
    seen = set()
    for exp in available("Z"):
        key = (exp.distance, exp.rounds)
        if exp.rounds in ROUNDS and key not in seen:
            seen.add(key)
            chosen.append(exp)

    print(f"device {device}   {len(chosen)} experiments   {EPOCHS} epochs\n")

    for exp in chosen:
        pending = [a for a in architectures if (exp.distance, exp.rounds, a) not in have]
        if not pending:
            print(f"{exp.directory.name}  (all requested decoders already recorded, skipped)\n")
            continue

        dets, obs = load(exp)
        series, mask = to_time_series(dets, exp)
        (tr, va, te), idx_test = split_shots(series, obs, mask)
        # All the decoders are evaluated on the same test shots.
        refs = reference_decoders(exp, obs, idx_test)

        print(f"{exp.directory.name}  d={exp.distance} rounds={exp.rounds}  "
              f"train {len(tr):,} val {len(va):,} test {len(te):,}")
        for name, (err, n) in sorted(refs.items()):
            print(f"     {name:<22} {err / n:.5f}   (Google's published prediction, same holdout)")
        print(f"     {'trivial':<22} {te.y.mean():.5f}   (holdout)")

        adj = torch.from_numpy(detector_graph(exp)).to(device)
        steps, width = series.shape[1], series.shape[2]
        slots, n_canonical = padded_coordinate_slots(exp)
        coord_slots = torch.from_numpy(slots).to(device)

        for arch in pending:
            torch.manual_seed(0)
            model = build(arch, steps, width, adj, coord_slots, n_canonical).to(device)
            model.set_mask(torch.from_numpy(mask).float().to(device))
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            loss_fn = torch.nn.BCEWithLogitsLoss()
            batch = 512

            x_all, y_all = torch.from_numpy(tr.x), torch.from_numpy(tr.y)
            best, best_state = float("inf"), None
            for _ in range(EPOCHS):
                model.train()
                order = torch.randperm(len(tr))
                for i in range(0, len(tr) - batch + 1, batch):
                    idx = order[i : i + batch]
                    opt.zero_grad(set_to_none=True)
                    loss = loss_fn(
                        model(x_all[idx].float().to(device)), y_all[idx].float().to(device)
                    )
                    loss.backward()
                    opt.step()
                _, wrong = choose_threshold(probabilities(model, va, device), va.y)
                if wrong / len(va) < best:
                    best = wrong / len(va)
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

            if best_state:
                model.load_state_dict(best_state)
            threshold, _ = choose_threshold(probabilities(model, va, device), va.y)
            errors = errors_at(probabilities(model, te, device), te.y, threshold)
            lo, hi = wilson_interval(errors, len(te))

            rows.append({
                "decoder": arch, "d": exp.distance, "rounds": exp.rounds,
                "experiment": exp.directory.name, "shots": len(te), "errors": errors,
                "logical_error_rate": errors / len(te), "ci_low": lo, "ci_high": hi,
            })
            have.add((exp.distance, exp.rounds, arch))
            print(f"     {arch:<22} {errors / len(te):.5f}   [{lo:.5f}, {hi:.5f}]  "
                  f"held-out {len(te):,} shots")

        for name, (err, n) in refs.items():
            if (exp.distance, exp.rounds, name) in have:
                continue
            lo, hi = wilson_interval(err, n)
            rows.append({
                "decoder": name, "d": exp.distance, "rounds": exp.rounds,
                "experiment": exp.directory.name, "shots": n, "errors": err,
                "logical_error_rate": err / n, "ci_low": lo, "ci_high": hi,
            })
            have.add((exp.distance, exp.rounds, name))
        if (exp.distance, exp.rounds, "trivial") not in have:
            t_err = int(te.y.sum())
            lo, hi = wilson_interval(t_err, len(te))
            rows.append({
                "decoder": "trivial", "d": exp.distance, "rounds": exp.rounds,
                "experiment": exp.directory.name, "shots": len(te), "errors": t_err,
                "logical_error_rate": t_err / len(te), "ci_low": lo, "ci_high": hi,
            })
            have.add((exp.distance, exp.rounds, "trivial"))

        # Free the memory before the next experiment.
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
