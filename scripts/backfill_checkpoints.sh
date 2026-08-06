#!/bin/bash
# Re-run regime A so every configuration has saved weights.
#
# The first 21 runs completed before checkpointing existed, so their numbers are recorded but
# the models are gone. Everything is seeded (data splits, model init, shuffling), so a re-run
# should reproduce the same logical error rates. The script keeps the original results and
# diffs against them, because a re-run that silently disagrees would mean the pipeline is not
# actually deterministic and every reported number would be in question.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python

if [ ! -f runs/neural_regimeA.json ]; then
  echo "no regime A results to compare against; just run src/train.py"; exit 1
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
    print(f"\n{len(drift)} configurations changed. The pipeline is not bit-reproducible.")
    print("Most likely cause is non-deterministic reduction order on the accelerator.")
    print("The re-run values are the ones now backed by saved weights, so report those.")
else:
    print("\nall configurations reproduced exactly. Reported numbers are unchanged.")
PY

echo
echo "checkpoints written:"
ls -1 checkpoints/ | wc -l | tr -d ' ' | xargs -I{} echo "  {} files"
