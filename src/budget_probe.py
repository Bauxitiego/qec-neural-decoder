"""Effect of the number of training shots on the ratio between the error of the networks and
MWPM.

With 120,000 shots and 8 epochs, the networks are close to MWPM at distance 3, but their
error rate is about ten times higher at distance 5. This script trains with more shots in
order to study if the difference depends on the amount of training.

The GNN is not included. At distance 5 its training takes about 110 times longer than the
MLP, which was too long for the available hardware. The results are therefore only valid for
the MLP and the ConvGRU.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from circuits import Config  # noqa: E402
from dataset import detector_graph, make_dataset  # noqa: E402
import train as trainmod  # noqa: E402

RUNS = Path(__file__).resolve().parent.parent / "runs"

CONFIGS = [Config(3, 3, 0.003), Config(5, 5, 0.003)]
BUDGETS = [(120_000, 8), (400_000, 25), (800_000, 40)]
ARCHITECTURES = ["mlp", "convgru"]
N_TEST = 200_000


def main() -> None:
    device = trainmod.pick_device()
    mwpm = {(r["d"], r["p"]): r["logical_error_rate"]
            for r in json.loads((RUNS / "mwpm_baseline.json").read_text())}

    rows = []
    print(f"{'d':>2}{'arch':>10}{'budget':>16}{'error':>10}{'vs MWPM':>10}{'secs':>8}")
    print("-" * 56)

    for cfg in CONFIGS:
        adj = torch.from_numpy(detector_graph(cfg)).to(device)
        reference = mwpm[(cfg.distance, cfg.p)]
        for n_train, epochs in BUDGETS:
            trainmod.N_TRAIN, trainmod.N_VAL, trainmod.N_TEST = n_train, 30_000, N_TEST
            trainmod.EPOCHS = epochs
            tr, va, te = make_dataset(cfg, n_train, 30_000, N_TEST)
            for arch in ARCHITECTURES:
                r = trainmod.train_one(arch, cfg, f"budget_{n_train}_{epochs}",
                                       tr, va, te, adj, device)
                rows.append({
                    "d": cfg.distance, "p": cfg.p, "arch": arch,
                    "n_train": n_train, "epochs": epochs,
                    "logical_error_rate": r.logical_error_rate,
                    "ci_low": r.ci_low, "ci_high": r.ci_high,
                    "mwpm": reference,
                    "ratio_to_mwpm": r.logical_error_rate / reference,
                    "train_seconds": r.train_seconds,
                })
                print(f"{cfg.distance:>2}{arch:>10}{f'{n_train//1000}k/{epochs}ep':>16}"
                      f"{r.logical_error_rate:>10.5f}{r.logical_error_rate/reference:>9.1f}x"
                      f"{r.train_seconds:>8.0f}")
                RUNS.mkdir(exist_ok=True)
                (RUNS / "budget_probe.json").write_text(json.dumps(rows, indent=2))
            del tr, va, te
            if device.type == "mps":
                torch.mps.empty_cache()
        print()


if __name__ == "__main__":
    main()
