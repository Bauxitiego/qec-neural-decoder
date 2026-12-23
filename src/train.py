"""Training and evaluation of the networks.

All the architectures use the same optimiser, schedule and number of training steps.

The result is the logical error rate on the test shots, which is the fraction of shots with
an incorrect prediction of the observable flip. `sinter` gives the same quantity for MWPM.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time as timing
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from baseline import wilson_interval  # noqa: E402
from circuits import Config, padded_coordinate_slots  # noqa: E402
from dataset import Split, detector_graph, make_dataset  # noqa: E402
from models import build  # noqa: E402

RUNS = Path(__file__).resolve().parent.parent / "runs"
CHECKPOINTS = Path(__file__).resolve().parent.parent / "checkpoints"

# The number of shots and epochs can be changed with environment variables. The default
# values are the ones used on a laptop, and they are too small for distance 5 (see
# src/budget_probe.py).
N_TRAIN = int(os.environ.get("QEC_N_TRAIN", 120_000))
N_VAL = int(os.environ.get("QEC_N_VAL", 30_000))
N_TEST = int(os.environ.get("QEC_N_TEST", 300_000))
BATCH = int(os.environ.get("QEC_BATCH", 1024))
EPOCHS = int(os.environ.get("QEC_EPOCHS", 8))
LR = float(os.environ.get("QEC_LR", 2e-3))


@dataclass
class Result:
    model: str
    d: int
    p: float
    regime: str
    shots: int
    errors: int
    logical_error_rate: float
    ci_low: float
    ci_high: float
    threshold: float
    params: int
    train_seconds: float
    best_val: float


def pick_device() -> torch.device:
    """CUDA if it is available, then MPS and then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def probabilities(model: nn.Module, split: Split, device: torch.device,
                  batch: int = 16_384) -> np.ndarray:
    model.eval()
    out = np.empty(len(split), dtype=np.float32)
    for i in range(0, len(split), batch):
        x = torch.from_numpy(split.x[i : i + batch]).float().to(device)
        out[i : i + batch] = torch.sigmoid(model(x)).cpu().numpy()
    return out


def errors_at(probs: np.ndarray, y: np.ndarray, threshold: float) -> int:
    return int(((probs > threshold).astype(np.uint8) != y).sum())


def choose_threshold(probs: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Select the decision threshold with the lowest error on the validation data.

    A threshold of 0.5 is only optimal when the probabilities are calibrated, and the flips
    are infrequent at low physical error rates. The threshold is selected with the
    validation data and then applied to the test data.
    """
    candidates = np.unique(np.concatenate([np.linspace(0.02, 0.98, 97), [0.5]]))
    best_t, best_e = 0.5, errors_at(probs, y, 0.5)
    for t in candidates:
        e = errors_at(probs, y, float(t))
        if e < best_e:
            best_t, best_e = float(t), e
    return best_t, best_e


def evaluate(model: nn.Module, split: Split, device: torch.device,
             threshold: float = 0.5) -> int:
    """Number of incorrect predictions for a decision threshold."""
    return errors_at(probabilities(model, split, device), split.y, threshold)


def train_one(
    name: str, cfg: Config, regime: str, tr: Split, va: Split, te: Split,
    adjacency: torch.Tensor | None, device: torch.device, quiet: bool = True,
    coord_slots: torch.Tensor | None = None, n_canonical: int | None = None,
) -> Result:
    torch.manual_seed(0)
    time_steps, width = tr.x.shape[1], tr.x.shape[2]
    model = build(name, time_steps, width, adjacency, coord_slots, n_canonical).to(device)
    model.set_mask(torch.from_numpy(tr.mask).float().to(device))
    params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    steps = EPOCHS * max(1, len(tr) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps)

    # Binary cross-entropy without class weights. The weights were tested and gave worse
    # results, because the predictions were not calibrated and there were more false
    # positives. With d=3 and p=0.003, the error rate of the GNN was 0.138, higher than the
    # 0.065 of the trivial decoder.
    loss_fn = nn.BCEWithLogitsLoss()

    x_all = torch.from_numpy(tr.x)
    y_all = torch.from_numpy(tr.y)
    best_val, best_state = math.inf, None
    start = timing.perf_counter()

    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(tr))
        for i in range(0, len(tr) - BATCH + 1, BATCH):
            idx = order[i : i + BATCH]
            x = x_all[idx].float().to(device)
            y = y_all[idx].float().to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            sched.step()

        val_probs = probabilities(model, va, device)
        _, val_wrong = choose_threshold(val_probs, va.y)
        val_err = val_wrong / len(va)
        if val_err < best_val:
            best_val = val_err
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if not quiet:
            print(f"    epoch {epoch + 1:>2}/{EPOCHS}  val {val_err:.5f}  best {best_val:.5f}")

    elapsed = timing.perf_counter() - start
    if best_state is not None:
        model.load_state_dict(best_state)

    # The threshold comes from the validation data and is applied once to the test data.
    threshold, _ = choose_threshold(probabilities(model, va, device), va.y)
    errors = evaluate(model, te, device, threshold)
    lo, hi = wilson_interval(errors, len(te))

    # Save the weights together with the decision threshold and the padding mask, which are
    # needed to use the model.
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "architecture": name,
            "time_steps": int(time_steps),
            "width": int(width),
            "mask": tr.mask,
            "threshold": float(threshold),
            "distance": cfg.distance,
            "rounds": cfg.rounds,
            "p": cfg.p,
            "regime": regime,
            "logical_error_rate": errors / len(te),
            "params": params,
        },
        CHECKPOINTS / f"{name}_{regime}_{cfg.label}.pt",
    )

    # Free the model and the memory of the accelerator. MPS keeps the memory between runs,
    # and without this step a sweep used 17GB on a machine with 16GB.
    del model, best_state, x_all, y_all
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()

    return Result(
        model=name, d=cfg.distance, p=cfg.p, regime=regime, shots=len(te), errors=errors,
        logical_error_rate=errors / len(te), ci_low=lo, ci_high=hi,
        threshold=threshold, params=params,
        train_seconds=round(elapsed, 1), best_val=best_val,
    )


def run(configs: list[Config], architectures: list[str], regime: str,
        circuit_fn=None, out_name: str = "neural_results.json") -> list[Result]:
    device = pick_device()
    print(f"device {device}   train {N_TRAIN:,}  val {N_VAL:,}  test {N_TEST:,}\n")

    # Resume. The configurations with results for all the requested architectures are not
    # run again.
    results: list[Result] = []
    existing = RUNS / out_name
    # QEC_FRESH ignores the recorded results. The results are committed to git, so without
    # this option a new clone would skip all the configurations.
    if os.environ.get("QEC_FRESH") in ("1", "true", "yes"):
        print("QEC_FRESH set: ignoring any existing results, running every configuration\n")
        existing = Path("/nonexistent")
    if existing.exists():
        for row in json.loads(existing.read_text()):
            results.append(Result(**row))
        have: dict[tuple, set[str]] = {}
        for r in results:
            have.setdefault((r.d, r.p, r.regime), set()).add(r.model)
        skipped = [c for c in configs
                   if have.get((c.distance, c.p, regime), set()) >= set(architectures)]
        if skipped:
            print(f"resuming: {len(results)} results found, skipping {len(skipped)} "
                  f"complete configs\n")
        configs = [c for c in configs if c not in skipped]

    for cfg in configs:
        circuit = circuit_fn(cfg) if circuit_fn else None
        tr, va, te = make_dataset(cfg, N_TRAIN, N_VAL, N_TEST, circuit)
        adj = torch.from_numpy(detector_graph(cfg, circuit)).to(device)
        slots, n_canonical = padded_coordinate_slots(cfg, circuit)
        coord_slots = torch.from_numpy(slots).to(device)
        print(f"{cfg.label}  regime {regime}  train flip {tr.flip_rate:.4f}")

        for name in architectures:
            r = train_one(name, cfg, regime, tr, va, te, adj, device,
                           coord_slots=coord_slots, n_canonical=n_canonical)
            results.append(r)
            print(
                f"    {name:<8} err {r.logical_error_rate:.5f} "
                f"[{r.ci_low:.5f}, {r.ci_high:.5f}]  {r.errors:>6,} wrong  {r.train_seconds:>6.1f}s"
            )
        print()

        RUNS.mkdir(exist_ok=True)
        (RUNS / out_name).write_text(json.dumps([asdict(x) for x in results], indent=2))

    return results


if __name__ == "__main__":
    from circuits import DISTANCES, ERROR_RATES
    from models import ARCHITECTURES

    # QEC_ARCHS selects the architectures that are trained. A configuration is skipped only
    # when all of them are recorded, so a new architecture can be added without training the
    # others again.
    archs = os.environ["QEC_ARCHS"].split(",") if "QEC_ARCHS" in os.environ else list(ARCHITECTURES)

    if len(sys.argv) > 1 and sys.argv[1] == "pilot":
        cfgs = [Config(3, 3, 0.003)]
    else:
        cfgs = [Config(d, d, p) for d in DISTANCES for p in ERROR_RATES]

    run(cfgs, archs, regime="A", out_name="neural_regimeA.json")
