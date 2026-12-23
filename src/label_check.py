"""Verification of the labels and of the trivial decoder.

It is run before training the networks, in order to detect three possible errors:

1. Inverted labels. The network would learn the opposite task, and the loss would still
   decrease.
2. Detection events and labels in a different order. The network would not learn.
3. A decoder that seems good but is not. Always predicting no flip has an error rate equal
   to the proportion of flips, so the other decoders should have a lower one.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from circuits import DISTANCES, ERROR_RATES, Config, sample, to_time_series  # noqa: E402

# QEC_RUNS_DIR changes the output folder. CI uses it, so its runs with fewer shots do not
# replace the reported results.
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

            # 1. The labels should be binary, with both values present.
            if set(np.unique(flips).tolist()) - {0, 1}:
                failures.append(f"{cfg.label}: observable is not binary")
            if trivial_err <= 0.0 or trivial_err >= 0.5:
                failures.append(f"{cfg.label}: degenerate flip rate {trivial_err:.4f}")

            # 2. The number of shots should be the same in the detection events and the
            #    labels.
            if series.shape[0] != flips.shape[0]:
                failures.append(f"{cfg.label}: shot count mismatch")

            # 3. The detection events should have information about the label. The shots
            #    with a logical flip should have more events on average. With the
            # labels in a different order, both averages would be similar.
            weight = series.reshape(series.shape[0], -1).sum(axis=1)
            w_flip = weight[flips == 1].mean() if flips.any() else float("nan")
            w_clean = weight[flips == 0].mean()
            if not (w_flip > w_clean):
                failures.append(
                    f"{cfg.label}: syndrome weight does not separate outcomes "
                    f"({w_flip:.2f} vs {w_clean:.2f}), labels may be shuffled"
                )

            # 4. The padded slots should be empty.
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
    (RUNS / "trivial_decoder.json").write_text(json.dumps(rows, indent=2))

    print()
    if failures:
        for f in failures:
            print(f"FAIL  {f}")
        print(f"\nlabel check: failed ({len(failures)} problems)")
        return 1

    print("pass  observables are binary and non-degenerate everywhere")
    print("pass  detection events and observables stay aligned across shots")
    print("pass  syndrome weight separates flipped from clean shots in every config")
    print("pass  padded slots remain empty after sampling")
    print("\nlabel check: passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
