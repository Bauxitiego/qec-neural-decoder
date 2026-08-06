"""Gate 2: trivial decoder and label sanity.

Blocking, and it runs before any model is written. Three ways this setup fails silently:

1. Label orientation. If the observable column were inverted, a network would learn the
   inverse task and still show a falling loss curve.
2. Shape. If detection events and observables were misaligned across shots, the model would
   train on mismatched pairs and simply plateau at chance.
3. A decoder that looks good but is not. A trivial always-predict-no-flip decoder achieves
   exactly the raw observable flip rate, so any real decoder must beat that number. It is
   the floor, and it is not zero.

The trivial decoder's error rate is also the honest yardstick for the neural model. Beating
chance is meaningless; beating this is the minimum bar, and beating MWPM is the actual goal.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from circuits import DISTANCES, ERROR_RATES, Config, sample, to_time_series  # noqa: E402

# QEC_RUNS_DIR lets CI and smoke runs write elsewhere. Reduced-shot runs writing to
# the real runs/ directory would silently overwrite reported results with weaker ones.
RUNS = Path(os.environ.get("QEC_RUNS_DIR",
                           Path(__file__).resolve().parent.parent / "runs"))
SHOTS = int(os.environ.get("QEC_MAX_SHOTS", 200_000))
SEED = 20260806


def main() -> int:
    baseline_path = RUNS / "mwpm_baseline.json"
    mwpm = {}
    if baseline_path.exists():
        for row in json.loads(baseline_path.read_text()):
            mwpm[(row["d"], row["p"])] = row["logical_error_rate"]

    rows = []
    failures = []

    print(f"{'config':>16} {'trivial err':>12} {'MWPM err':>10} {'MWPM better by':>15}")
    print("-" * 58)

    for d in DISTANCES:
        for p in ERROR_RATES:
            cfg = Config(d, d, p)
            dets, obs = sample(cfg, shots=SHOTS, seed=SEED)
            series, mask = to_time_series(dets, cfg)

            flips = obs[:, 0].astype(np.uint8)
            trivial_err = float(flips.mean())

            # 1. Labels must be genuinely binary and non-degenerate. An all-zero or all-one
            #    observable column would make the task vacuous and is worth failing loudly.
            if set(np.unique(flips).tolist()) - {0, 1}:
                failures.append(f"{cfg.label}: observable is not binary")
            if trivial_err <= 0.0 or trivial_err >= 0.5:
                failures.append(f"{cfg.label}: degenerate flip rate {trivial_err:.4f}")

            # 2. Shots must stay aligned between detection events and observables.
            if series.shape[0] != flips.shape[0]:
                failures.append(f"{cfg.label}: shot count mismatch")

            # 3. Detection events must carry information about the label. If shots were
            #    shuffled relative to labels, syndrome weight would be independent of the
            #    outcome. Higher-weight syndromes should accompany more logical flips.
            weight = series.reshape(series.shape[0], -1).sum(axis=1)
            w_flip = weight[flips == 1].mean() if flips.any() else float("nan")
            w_clean = weight[flips == 0].mean()
            if not (w_flip > w_clean):
                failures.append(
                    f"{cfg.label}: syndrome weight does not separate outcomes "
                    f"({w_flip:.2f} vs {w_clean:.2f}), labels may be shuffled"
                )

            # 4. Padding must remain empty after sampling, not just in the unit check.
            if series[:, mask == 0].sum() != 0:
                failures.append(f"{cfg.label}: padded slots contain data")

            m = mwpm.get((d, p))
            ratio = f"{trivial_err / m:.1f}x" if m else "n/a"
            rows.append(
                {
                    "d": d, "p": p, "shots": SHOTS,
                    "trivial_error_rate": trivial_err,
                    "mwpm_error_rate": m,
                    "syndrome_weight_flip": float(w_flip),
                    "syndrome_weight_clean": float(w_clean),
                }
            )
            print(
                f"{cfg.label:>16} {trivial_err:>12.5f} "
                f"{m if m is not None else float('nan'):>10.5f} {ratio:>15}"
            )

    RUNS.mkdir(exist_ok=True)
    (RUNS / "gate2_trivial.json").write_text(json.dumps(rows, indent=2))

    print()
    if failures:
        for f in failures:
            print(f"FAIL  {f}")
        print(f"\nGATE 2: FAIL ({len(failures)} problems)")
        return 1

    print("pass  observables are binary and non-degenerate everywhere")
    print("pass  detection events and observables stay aligned across shots")
    print("pass  syndrome weight separates flipped from clean shots in every config")
    print("pass  padded slots remain empty after sampling")
    print("\nGATE 2: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
