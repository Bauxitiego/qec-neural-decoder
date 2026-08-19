"""Training and evaluation for the neural decoders.

Every architecture gets the same optimiser, the same schedule and the same number of
gradient steps. Tuning one model harder than another would turn an architecture comparison
into a search-budget comparison.

The reported number is logical error rate on held-out shots: the fraction where the
predicted observable flip disagrees with the truth. That is the same quantity `sinter`
reports for MWPM, so the two are directly comparable.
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

# Budget is environment-configurable so the same code can run a laptop-sized sweep and a
# GPU-sized one without editing source. The defaults are the laptop values; they are too
# small at distance 5, which src/budget_probe.py measures rather than assumes.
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
    """CUDA first, then Apple's MPS, then CPU.

    The CUDA branch matters: without it this silently runs on CPU in Colab, which is slower
    than the laptop it was meant to offload from and gives no sign that anything is wrong.
    """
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
    """Pick the decision threshold that minimises error on validation.

    A fixed 0.5 is only optimal when the predicted probabilities are calibrated, and at low
    physical error rates the positive class is rare enough that small miscalibration costs
    more than the signal is worth. Choosing on validation and applying to test keeps the
    test set clean while removing an arbitrary constant from the comparison.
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
    """Number of shots the decoder gets wrong at a given decision threshold."""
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

    # Plain BCE, deliberately. Class reweighting was tried and made things worse: it pushes
    # predictions toward the rare flip class, breaks calibration, and a fixed 0.5 threshold
    # then converts that into false positives. On the d=3 p=0.003 pilot the GNN landed at
    # 0.138, worse than the 0.065 trivial floor. Calibrated probabilities plus a threshold
    # chosen on validation handles the class imbalance without distorting the model.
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

    # Threshold is fixed on validation, then applied once to test. Choosing it on test
    # would leak the answer into the number being reported.
    threshold, _ = choose_threshold(probabilities(model, va, device), va.y)
    errors = evaluate(model, te, device, threshold)
    lo, hi = wilson_interval(errors, len(te))

    # Save the trained weights. Without this a sweep produces numbers and nothing you can
    # publish, share, or rerun without retraining from scratch. The decision threshold and
    # the padding mask travel with the weights, because a checkpoint that needs either of
    # them reconstructed by hand is not really reusable.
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

    # Release the model and empty the accelerator cache before returning. On Apple Silicon
    # GPU memory is system memory, and PyTorch's MPS allocator caches aggressively without
    # releasing between runs. Sweeping without this grew one process to 17GB on a 16GB
    # machine and drove it into swap, where it stalled entirely.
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

    # Resume. A sweep that dies at run 21 of 24 should not restart from zero, and on a
    # memory-constrained machine that is not hypothetical: the first attempt at this sweep
    # was killed after thrashing into swap. Configurations with a full set of architectures
    # already recorded are skipped.
    results: list[Result] = []
    existing = RUNS / out_name
    # QEC_FRESH ignores committed results. Resume exists so a killed sweep does not restart
    # from zero, but results are committed to git, so a fresh clone would happily "resume"
    # from another machine's numbers at a different budget and skip the entire sweep. That
    # is exactly what happened on the first Colab run.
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

    # QEC_ARCHS restricts which decoders (re)train this run, matching resume's per-config
    # skip: a config is only skipped when every requested architecture is already recorded,
    # so filtering here is what lets a new architecture join without redoing the old ones.
    archs = os.environ["QEC_ARCHS"].split(",") if "QEC_ARCHS" in os.environ else list(ARCHITECTURES)

    if len(sys.argv) > 1 and sys.argv[1] == "pilot":
        cfgs = [Config(3, 3, 0.003)]
    else:
        cfgs = [Config(d, d, p) for d in DISTANCES for p in ERROR_RATES]

    run(cfgs, archs, regime="A", out_name="neural_regimeA.json")
