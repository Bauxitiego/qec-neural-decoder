"""Upload the trained decoders to the Hugging Face Hub.

The script copies the checkpoints, writes the model card with the tables generated from
`runs/RESULTS.json`, and uploads the folder. The values in the text of the card are not
generated, so they have to be revised if the results change.

It needs an active login (`hf auth login`).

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


NAMES = {"mlp": "MLP", "convgru": "ConvGRU", "gnn": "GNN", "transformer": "transformer"}
NOISE = {
    "s0_x0": "uniform",
    "s0_x0.0005": "crosstalk",
    "s1.75_x0": "different rates, 1.75",
    "s1.75_x0.0015": "both, strongest",
    "s1_x0": "different rates, 1.0",
    "s1_x0.0005": "different rates and crosstalk",
}
WINNER = {"indistinguishable": "no clear difference", "mwpm": "MWPM", "neural": "network"}
LOWER = {"indistinguishable": "no clear difference", "mwpm": "no, higher", "neural": "yes"}


def card(res: dict, username: str) -> str:
    a_rows = [
        [str(r["d"]), f"{r['p']:g}", f"{r['trivial']:.5f}", f"{r['mwpm']:.5f}",
         f"{r[r['best_neural']]:.5f}", NAMES[r["best_neural"]], WINNER[r["verdict"]]]
        for r in res["regime_a"]
    ]
    b_rows = [
        [str(r["d"]), NOISE[r["noise"]], f"`{r['noise']}`", f"{r['mwpm_true']:.5f}",
         f"{r['mwpm_misspecified']:.5f}", f"{r['mismatch_penalty']:.2f}x",
         f"{r[r['best_neural']]:.5f}", LOWER[r["verdict_vs_misspecified"]]]
        for r in res["regime_b"]
    ]
    d_rows = [
        [str(r["d"]), str(r["rounds"]), f"{r['trivial']:.5f}", f"{r['pymatching']:.5f}",
         f"{r['correlated_matching']:.5f}",
         f"{r[r['best_neural']]:.5f} ({NAMES[r['best_neural']]})"]
        for r in res["device"]
    ]
    probe = json.loads((RUNS / "budget_probe.json").read_text())
    budget_rows = [
        [f"{r['n_train']:,}", str(r["epochs"]), f"{r['logical_error_rate']:.5f}",
         f"{r['ratio_to_mwpm']:.1f}x"]
        for r in probe if r["d"] == 5 and r["arch"] == "mlp"
    ]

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

This repository contains the weights of four neural networks that decode the surface code. They were trained in
order to compare them with minimum-weight perfect matching (MWPM), the standard decoder, when the noise model given
to MWPM is incorrect. The code and the design of the experiments are on
[GitHub](https://github.com/{username}/qec-neural-decoder).

The networks are an MLP, a ConvGRU, a graph neural network (GNN) and a recurrent transformer. The largest one has
1.17 times the parameters of the smallest one, and all of them use the same optimiser and number of training steps.
The transformer is based on the idea of AlphaQubit (Bausch et al., Nature, 2024): attention between the detectors
of a round, and a recurrent state for each stabiliser between rounds. It is much smaller than the original.

## Usage

Each file contains the weights, the decision threshold selected with the validation data and the padding mask:

```python
import torch
ckpt = torch.load("mlp_A_d3_r3_p0.003.pt", weights_only=False)
print(ckpt["architecture"], ckpt["distance"], ckpt["p"], ckpt["logical_error_rate"])
```

With `weights_only=False`, the file can execute code when it is loaded. For this reason, it should only be opened
if the source is trusted. The models are defined in the GitHub repository. The name of each file gives the
architecture, the type of noise, the distance, the number of rounds and the physical error rate.

## Results with different types of noise

In these experiments the total amount of noise is constant and only its structure changes. After adding different
error rates or crosstalk, the base error rate was reduced until the number of detection events was similar to the
uniform circuit. MWPM was evaluated twice, with the correct noise model and with a uniform one. Two decoders are
considered different only when their 95% confidence intervals do not overlap.

{table(["Distance", "Noise", "Name in the files", "MWPM, correct model", "MWPM, uniform model", "Ratio", "Best network", "Lower error than uniform MWPM"], b_rows)}

The ratio is the error rate of MWPM with the uniform model divided by the one with the correct model. At distance 3,
the error rate of the networks is similar to MWPM with the correct model. Different error rates between qubits have
a small effect on MWPM, while crosstalk increases its error rate by up to a factor of 2.0. At distance 5, MWPM has a
lower error rate than the networks in all the cases.

## Effect of the training data

The next table shows the MLP at distance 5 with different numbers of training shots.

{table(["Training shots", "Epochs", "Logical error rate", "Ratio to MWPM"], budget_rows)}

The ratio is still decreasing with 800,000 shots. The networks of the previous section were trained with 400,000
shots and 12 epochs. The results at distance 5 therefore depend on the amount of training data, and they should not
be used to compare the architectures with MWPM in general.

## Results with uniform noise

In this case the noise model of MWPM is correct.

{table(["Distance", "p", "No correction", "MWPM", "Best network", "Architecture", "Lower error"], a_rows)}

At distance 3 the best network is the MLP, and its error rate is lower than MWPM only at p = 0.01. At distance 5 the
best network is the GNN, and MWPM is better at all the error rates.

## Results with data from Google Sycamore

The networks were also trained with the measurements published by Google in 2023. The reference decoders are the
predictions published with the data, for the same test shots.

{table(["Distance", "Rounds", "No correction", "MWPM", "Correlated matching", "Best network"], d_rows)}

At distance 3 with 5 rounds, the difference between the transformer and MWPM is inside the confidence intervals, and
correlated matching has the lowest value. In the other three experiments the networks are worse than MWPM. With 25
rounds, their result is close to not applying any correction. Each experiment has 35,000 shots for training, which
is a possible cause of these results.

## Limitations

Only distances 3 and 5 were studied, with one code and one model of crosstalk. The simulations do not include leakage
or changes of the device with time. The networks at distance 5 were trained with a limited number of shots.
AlphaQubit was trained with much more data, and the results are not comparable.

## License

The code and the weights are under the MIT license. The Sycamore data was published by Google Quantum AI under
CC BY 4.0. Its attribution is in the
[dataset](https://huggingface.co/datasets/{username}/surface-code-syndromes).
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
