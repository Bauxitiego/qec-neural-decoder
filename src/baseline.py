"""MWPM baseline and Gate 1.

Gate 1 is blocking. Before any model exists, the classical decoder has to reproduce known
surface code behaviour: below threshold, increasing the code distance lowers the logical
error rate; above threshold it raises it; the crossing sits somewhere around half a percent
to one percent for circuit-level noise.

If that does not hold, the harness is wrong and no neural result computed on top of it would
mean anything. This is the step that was skipped in an earlier project, and it cost a day.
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

# QEC_RUNS_DIR lets CI and smoke runs write elsewhere. Reduced-shot runs writing to
# the real runs/ directory would silently overwrite reported results with weaker ones.
RUNS = Path(os.environ.get("QEC_RUNS_DIR",
                           Path(__file__).resolve().parent.parent / "runs"))
MAX_SHOTS = int(os.environ.get("QEC_MAX_SHOTS", 200_000))
MAX_ERRORS = int(os.environ.get("QEC_MAX_ERRORS", 2_000))


def wilson_interval(errors: int, shots: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval. Normal approximation breaks down at the low error rates
    that matter most here, which is exactly where the decoders have to be told apart."""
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


def check_gate_1(rows: list[dict]) -> bool:
    """Distance should help below threshold and hurt above it, with a crossing between."""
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
        # Only call a direction when the intervals do not overlap.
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
        print("FAIL  distance never helps. Below threshold, d=5 must beat d=3.")
        ok = False
    else:
        print(f"pass  distance helps at p = {', '.join(f'{x:g}' for x in helps)}")

    if not hurts:
        print("WARN  distance never hurts, so the sweep may not reach above threshold.")
    else:
        print(f"pass  distance hurts at p = {', '.join(f'{x:g}' for x in hurts)}")
        if max(helps) > min(hurts):
            print("FAIL  helps and hurts regions overlap. There is no clean crossing.")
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

    ok = check_gate_1(rows)
    print(f"\nGATE 1: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)
