#!/bin/bash
# Run regime A again in order to save the weights of every configuration.
#
# The first 21 runs were done before the checkpoints were added, so only their results were
# recorded. The seeds are fixed, and the new error rates should be equal to the first ones.
# The script keeps the original results and compares both.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python

if [ ! -f runs/neural_regimeA.json ]; then
  echo "there are no regime A results to compare. Run src/train.py"; exit 1
fi

cp runs/neural_regimeA.json runs/neural_regimeA_before_backfill.json
rm runs/neural_regimeA.json          # resume would otherwise skip everything

echo "re-running regime A with checkpointing..."
$PY -u src/train.py

$PY - <<'PY'
import json
from pathlib import Path

before = {(r["model"], r["d"], r["p"]): r for r in json.loads(Path("runs/neural_regimeA_before_backfill.json").read_text())}
after  = {(r["model"], r["d"], r["p"]): r for r in json.loads(Path("runs/neural_regimeA.json").read_text())}

shared = sorted(set(before) & set(after))
print(f"\ncomparing {len(shared)} configurations against the pre-backfill run\n")
print(f"{'model':<9}{'d':>2}{'p':>8}{'before':>10}{'after':>10}{'delta':>10}")
print("-" * 49)

drift = []
for key in shared:
    b, a = before[key]["logical_error_rate"], after[key]["logical_error_rate"]
    flag = "" if b == a else "  <-- differs"
    if b != a:
        drift.append((key, b, a))
    print(f"{key[0]:<9}{key[1]:>2}{key[2]:>8.4f}{b:>10.5f}{a:>10.5f}{a - b:>10.5f}{flag}")

if drift:
    print(f"\n{len(drift)} configurations changed. The results are not identical.")
    print("A possible cause is the order of the operations on the accelerator.")
    print("The new values correspond to the saved weights and should be reported.")
else:
    print("\nall the configurations gave the same results.")
PY

echo
echo "checkpoints written:"
ls -1 checkpoints/ | wc -l | tr -d ' ' | xargs -I{} echo "  {} files"
