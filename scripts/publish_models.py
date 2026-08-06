"""Assemble and push the trained decoders to the Hugging Face Hub.

Run after the sweeps finish. It builds a model repo from the checkpoints, writes a model card
whose tables are generated from `runs/RESULTS.json` rather than typed by hand, and pushes.

You must be logged in already (`hf auth login`). This script never handles a token.

Usage:
    python scripts/publish_models.py --dry-run      # build locally, do not push
    python scripts/publish_models.py --push         # build and upload
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
CHECKPOINTS = ROOT / "checkpoints"
STAGING = ROOT / "hf_model"
REPO = "surface-code-neural-decoder"


def results() -> dict:
    path = RUNS / "RESULTS.json"
    if not path.exists():
        raise SystemExit("run src/export_results.py first")
    return json.loads(path.read_text())


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def card(res: dict, username: str) -> str:
    a_rows = [
        [str(r["d"]), f"{r['p']:g}", f"{r.get('trivial', float('nan')):.5f}",
         f"{r['mwpm']:.5f}", f"{r[r['best_neural']]:.5f}", r["best_neural"], r["verdict"]]
        for r in res["regime_a"]
    ]
    b_rows = [
        [str(r["d"]), f"`{r['noise']}`",
         f"{r['mwpm_true']:.5f}" if r.get("mwpm_true") is not None else "n/a",
         f"{r['mwpm_misspecified']:.5f}",
         f"{r['mismatch_penalty']:.2f}x" if r.get("mismatch_penalty") else "n/a",
         f"{r[r['best_neural']]:.5f}", r["verdict_vs_misspecified"]]
        for r in res["regime_b"]
    ]
    d_rows = [
        [str(r["d"]), str(r["rounds"]), f"{r.get('trivial', float('nan')):.5f}",
         f"{r.get('pymatching', float('nan')):.5f}",
         f"{r.get('correlated_matching', float('nan')):.5f}",
         f"{r[r['best_neural']]:.5f}", r.get("verdict_vs_pymatching", "n/a")]
        for r in res["device"]
    ]

    budget = ""
    probe = RUNS / "budget_probe.json"
    if probe.exists():
        rows = json.loads(probe.read_text())
        d5 = [r for r in rows if r["d"] == 5 and r["arch"] == "mlp"]
        if d5:
            budget = "\n\n### The distance-5 numbers are budget-limited\n\n" + table(
                ["training shots", "epochs", "logical error rate", "vs MWPM"],
                [[f"{r['n_train']:,}", str(r["epochs"]), f"{r['logical_error_rate']:.5f}",
                  f"{r['ratio_to_mwpm']:.1f}x"] for r in d5],
            ) + (
                "\n\nThe main sweep trains at the smallest budget above. At distance 5 that is "
                "not enough, and the curve had not flattened at the largest budget tested. "
                "Read the distance-5 rows as a statement about training budget, not about "
                "architecture."
            )

    return f"""---
license: mit
library_name: pytorch
tags:
  - quantum-computing
  - quantum-error-correction
  - surface-code
  - syndrome-decoding
  - physics
datasets:
  - {username}/surface-code-syndromes
---

# Neural decoders for the surface code

Trained decoders from a study of **when learned decoders beat minimum-weight perfect
matching, and why**. Three architectures (MLP, convolutional-recurrent, graph neural network)
held within 1.2x of each other on parameter count and trained under an identical budget.

The interesting result is not that a network can decode. It is where matching stops being
near-optimal.

## What the checkpoints contain

Each `.pt` file carries the weights, the decision threshold chosen on validation, the padding
mask, and the configuration it was trained for. A checkpoint that needs the threshold or mask
reconstructed by hand is not reusable, so they travel together.

```python
import torch
ckpt = torch.load("mlp_A_d3_r3_p0.003.pt", weights_only=False)
print(ckpt["architecture"], ckpt["distance"], ckpt["p"], ckpt["logical_error_rate"])
```

Model definitions are in the repo: [github.com/{username}/qec-neural-decoder](https://github.com/{username}/qec-neural-decoder).

## Regime A: uniform noise, the control

Matching's noise model is correct here, so matching is near-optimal and is expected to win.

{table(["d", "p", "trivial", "MWPM", "best neural", "arch", "winner"], a_rows) if a_rows else "_pending_"}
{budget}

## Regime B: correlated noise, total noise held constant

Per-qubit error rates and neighbour crosstalk, with the base rate scaled down so mean
detection-event density matches regime A. Only the *structure* of the noise changes, not the
amount. "MWPM true" is given the real noise model; "MWPM mis-specified" is given the uniform
one, which is the realistic case on hardware where calibration is imperfect.

{table(["d", "noise", "MWPM true", "MWPM mis-spec", "penalty", "best neural", "vs mis-spec"], b_rows) if b_rows else "_pending_"}

## Real device: Google Sycamore

Evaluated on published syndrome measurements, with Google's own decoder predictions as
baselines, so no reimplementation sits between these models and the comparison.

{table(["d", "rounds", "trivial", "pymatching", "correlated", "best neural", "vs pymatching"], d_rows) if d_rows else "_pending_"}

## Honest scope

- Distance 3 and 5 only.
- The architectures are known architectures. The measurement is the contribution.
  State of the art is AlphaQubit (Google DeepMind, Nature 2024), trained with vastly more
  compute on real device data.
- Simulated noise for regimes A and B. Real hardware has leakage and drift, neither modelled.
- The distance-5 models are budget-limited, as the table above shows.

## License

MIT for the code and weights. The device evaluation uses data released by Google Quantum AI
under CC-BY-4.0; see the dataset card for attribution.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--username", default="Bauxitiego")
    args = ap.parse_args()
    if not (args.push or args.dry_run):
        ap.error("pass --push or --dry-run")

    ckpts = sorted(CHECKPOINTS.glob("*.pt"))
    if not ckpts:
        raise SystemExit(f"no checkpoints in {CHECKPOINTS}")

    if STAGING.exists():
        shutil.rmtree(STAGING)
    (STAGING / "checkpoints").mkdir(parents=True)
    for c in ckpts:
        shutil.copy2(c, STAGING / "checkpoints" / c.name)
    shutil.copy2(RUNS / "RESULTS.json", STAGING / "RESULTS.json")
    (STAGING / "README.md").write_text(card(results(), args.username))

    total = sum(f.stat().st_size for f in STAGING.rglob("*") if f.is_file())
    print(f"staged {len(ckpts)} checkpoints, {total/1e6:.1f} MB, at {STAGING}")

    if args.dry_run:
        print("dry run, not pushing")
        return

    hf = ROOT / ".venv" / "bin" / "hf"
    who = subprocess.run([hf, "auth", "whoami"], capture_output=True, text=True)
    if who.returncode != 0:
        raise SystemExit("not logged in. Run: .venv/bin/hf auth login")
    print(who.stdout.strip())

    subprocess.run([hf, "repo", "create", REPO, "--repo-type", "model"], check=False)
    subprocess.run([hf, "upload", REPO, str(STAGING), ".", "--repo-type", "model"], check=True)
    print(f"\nhttps://huggingface.co/{args.username}/{REPO}")


if __name__ == "__main__":
    main()
