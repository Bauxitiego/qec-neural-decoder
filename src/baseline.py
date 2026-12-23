"""MWPM baseline and verification of the threshold.

Before training a network, the classical decoder should show the known behaviour of the
surface code. Below the threshold, a larger distance reduces the logical error rate, and
above the threshold it increases it. With circuit-level noise, the threshold is
approximately between 0.5% and 1%. Another result would indicate an error in the simulation.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import sinter

sys.path.insert(0, str(Path(__file__).parent))
from circuits import DISTANCES, ERROR_RATES, Config, build_circuit  # noqa: E402

# QEC_RUNS_DIR changes the output folder. CI uses it, so its runs with fewer shots do not
# replace the reported results.
RUNS = Path(os.environ.get("QEC_RUNS_DIR",
                           Path(__file__).resolve().parent.parent / "runs"))
MAX_SHOTS = int(os.environ.get("QEC_MAX_SHOTS", 200_000))
MAX_ERRORS = int(os.environ.get("QEC_MAX_ERRORS", 2_000))


def wilson_interval(errors: int, shots: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval. The normal approximation is not adequate for the low error
    rates of this study.
    """
    if shots == 0:
        return (0.0, 1.0)
    p = errors / shots
    d = 1 + z**2 / shots
    centre = (p + z**2 / (2 * shots)) / d
    half = z * math.sqrt(p * (1 - p) / shots + z**2 / (4 * shots**2)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def collect() -> list[dict]:
    tasks = [
        sinter.Task(
            circuit=build_circuit(cfg),
            json_metadata={"d": cfg.distance, "r": cfg.rounds, "p": cfg.p},
        )
        for cfg in (Config(d, d, p) for d in DISTANCES for p in ERROR_RATES)
    ]

    results = sinter.collect(
        num_workers=max(1, (os.cpu_count() or 4) - 1),
        tasks=tasks,
        decoders=["pymatching"],
        max_shots=MAX_SHOTS,
        max_errors=MAX_ERRORS,
        print_progress=False,
    )

    rows = []
    for r in results:
        lo, hi = wilson_interval(r.errors, r.shots)
        rows.append(
            {
                "d": r.json_metadata["d"],
                "p": r.json_metadata["p"],
                "shots": r.shots,
                "errors": r.errors,
                "logical_error_rate": r.errors / r.shots if r.shots else float("nan"),
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    return sorted(rows, key=lambda x: (x["p"], x["d"]))


def check_threshold(rows: list[dict]) -> bool:
    """Verify that a larger distance reduces the error below the threshold and increases it
    above.
    """
    by_p: dict[float, dict[int, dict]] = {}
    for row in rows:
        by_p.setdefault(row["p"], {})[row["d"]] = row

    print(f"\n{'p':>8} {'d=3':>12} {'d=5':>12}  {'d5 vs d3':>10}  verdict")
    print("-" * 62)

    helps, hurts = [], []
    for p in sorted(by_p):
        a, b = by_p[p].get(3), by_p[p].get(5)
        if not a or not b:
            continue
        # The error rates are considered different only when the intervals do not overlap.
        if b["ci_high"] < a["ci_low"]:
            verdict, sep = "distance helps", True
            helps.append(p)
        elif b["ci_low"] > a["ci_high"]:
            verdict, sep = "distance hurts", True
            hurts.append(p)
        else:
            verdict, sep = "indistinguishable", False
        ratio = b["logical_error_rate"] / a["logical_error_rate"]
        print(
            f"{p:>8.4f} {a['logical_error_rate']:>12.5f} {b['logical_error_rate']:>12.5f}"
            f"  {ratio:>10.2f}  {verdict}{'' if sep else ' (overlapping)'}"
        )

    print()
    ok = True
    if not helps:
        print("FAIL  the larger distance never reduces the error rate")
        ok = False
    else:
        print(f"pass  distance helps at p = {', '.join(f'{x:g}' for x in helps)}")

    if not hurts:
        print("WARN  distance never hurts, so the error rates may all be below the threshold.")
    else:
        print(f"pass  distance hurts at p = {', '.join(f'{x:g}' for x in hurts)}")
        if max(helps) > min(hurts):
            print("FAIL  the ranges below and above the threshold overlap")
            ok = False
        else:
            print(f"pass  threshold lies between p = {max(helps):g} and p = {min(hurts):g}")

    return ok


if __name__ == "__main__":
    print(f"collecting MWPM baseline, up to {MAX_SHOTS:,} shots or {MAX_ERRORS:,} errors each")
    rows = collect()

    RUNS.mkdir(exist_ok=True)
    (RUNS / "mwpm_baseline.json").write_text(json.dumps(rows, indent=2))

    print(f"\n{'d':>3} {'p':>8} {'shots':>9} {'errors':>8} {'logical err':>12}  95% CI")
    print("-" * 68)
    for r in rows:
        print(
            f"{r['d']:>3} {r['p']:>8.4f} {r['shots']:>9,} {r['errors']:>8,} "
            f"{r['logical_error_rate']:>12.5f}  [{r['ci_low']:.5f}, {r['ci_high']:.5f}]"
        )

    ok = check_threshold(rows)
    print(f"\nthreshold check: {'passed' if ok else 'failed'}")
    sys.exit(0 if ok else 1)
