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
            budget = table(
                ["training shots", "epochs", "logical error rate", "vs MWPM"],
                [[f"{r['n_train']:,}", str(r["epochs"]), f"{r['logical_error_rate']:.5f}",
                  f"{r['ratio_to_mwpm']:.1f}x"] for r in d5],
            ) + (
                "\n\nThe sweep above ran at 400,000 shots and 12 epochs, between the first "
                "two rows. At distance 3 the networks saturate by the second row and settle "
                "slightly under matching. At distance 5 they are still improving at the "
                "largest budget tested, going 12.1x to 5.4x to 3.3x without flattening.\n\n"
                "So the distance-5 numbers are a statement about how long I trained. "
                "Read them as an architecture result and you will draw the wrong "
                "conclusion, which is the whole reason this section is here."
            )

    d3_gap = ""
    b_rows_d3 = [r for r in res["regime_b"] if r["d"] == 3 and r.get("mismatch_penalty")]
    if b_rows_d3:
        worst = max(b_rows_d3, key=lambda r: r["mismatch_penalty"])
        d3_gap = f"{worst['mismatch_penalty']:.2f}x"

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

Weights from a study of when learned decoders beat minimum-weight perfect matching, and why.
Anyone can train a network to decode a surface code; that has been done since 2017. The
question here is narrower. Matching is near-optimal when its noise model is right, so the
only place a learned decoder can win is where that model is wrong. This measures how much it
wins by, and at what point it stops.

Three architectures, all within 1.2x of each other on parameter count and given identical
optimiser, schedule and step budget. Comparing a big model to a small one, or one tuned
harder than another, measures capacity or patience rather than architecture.

## Using a checkpoint

Weights, the decision threshold picked on validation, and the padding mask all travel in the
same file. A checkpoint that makes you reconstruct the threshold by hand is not really
reusable.

```python
import torch
ckpt = torch.load("mlp_A_d3_r3_p0.003.pt", weights_only=False)
print(ckpt["architecture"], ckpt["distance"], ckpt["p"], ckpt["logical_error_rate"])
```

Model definitions live in [github.com/{username}/qec-neural-decoder](https://github.com/{username}/qec-neural-decoder).
Filenames encode architecture, regime, distance, rounds and physical error rate.

## The result

Regime B holds total noise constant and varies only its structure: the base error rate is
scaled down by bisection until detection-event density matches the uniform control, so a
"correlated noise" arm cannot secretly be a "more noise" arm. Matching is run twice, once
with the true noise model and once with the uniform one it would actually have on hardware.

{table(["d", "noise", "MWPM true", "MWPM mis-spec", "penalty", "best neural", "vs mis-spec"], b_rows) if b_rows else "_pending_"}

At distance 3 the networks track true-model matching and beat the mis-specified version by up
to {d3_gap}. Two rows are worth reading closely. Per-qubit rate spread on its own barely
costs matching anything, around 1.01x, because a mis-weighted graph is still roughly the
right graph. Crosstalk costs it 1.85x, because correlated errors have no edge to live on.
Rate variation is survivable; correlation is not.

At distance 5 matching wins every row. The next section is why.

## Why distance 5 loses

{budget or "_probe pending_"}

## Regime A: uniform noise

The control. Matching's model is exactly right here, so it should win, and mostly it does.

{table(["d", "p", "trivial", "MWPM", "best neural", "arch", "winner"], a_rows) if a_rows else "_pending_"}

One row is not a tie: at distance 3 and p=0.01 the MLP beats matching outright with
non-overlapping intervals. That was not the expected outcome in the regime designed to
favour matching.

The architecture ordering also flips with distance. The plain MLP is best at distance 3, the
graph network at distance 5. The graph prior costs more than it returns until the code is
large enough for the structure to carry information.

## Real device: Google Sycamore

Syndromes from Google's 2023 experiment, with their own published decoder predictions as
baselines, scored on identical held-out shots. No reimplementation sits between these models
and the comparison.

{table(["d", "rounds", "trivial", "pymatching", "correlated", "best neural", "vs pymatching"], d_rows) if d_rows else "_pending_"}

These lose, and the 25-round row loses badly enough to be worth stating plainly: 0.489
against a trivial floor of 0.490 means the model learned essentially nothing. Each experiment
has 50,000 shots, so 35,000 to train on, against a 200-detector input with a base flip rate
near 50 percent. That is not enough supervision, and no amount of architecture fixes it.

It is also the most practically useful thing in this repo. Simulated syndromes are free.
Hardware shots are not, and the shot budget is what actually limits learned decoders on real
machines.

## Scope

Distance 3 and 5, one code, one crosstalk model. The architectures are standard; the
measurement is the part that is mine. State of the art is AlphaQubit from Google DeepMind,
which used far more compute and real device data, and nothing here competes with it.
Regimes A and B are simulated, so leakage and calibration drift are absent. The distance-5
models remain budget-limited.

## License

MIT for code and weights. The device evaluation uses data released by Google Quantum AI under
CC-BY-4.0; attribution is on the dataset card.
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
