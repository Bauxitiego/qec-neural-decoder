"""Comparison tables, error suppression, and the headline figure.

Reads whatever result files exist and reports on those, so it can be run mid-sweep. Any
decoder comparison is only called when the Wilson intervals do not overlap; overlapping
intervals are reported as indistinguishable rather than silently ranked.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
FIGS = ROOT / "figures"


def load(name: str):
    path = RUNS / name
    return json.loads(path.read_text()) if path.exists() else None


def separated(a: dict, b: dict) -> bool:
    """True when the two confidence intervals do not overlap."""
    return a["ci_high"] < b["ci_low"] or b["ci_high"] < a["ci_low"]


def regime_a_table() -> None:
    mwpm = load("mwpm_baseline.json")
    trivial = load("gate2_trivial.json")
    neural = load("neural_regimeA.json")
    if not (mwpm and neural):
        print("regime A: results incomplete, skipping\n")
        return

    m = {(r["d"], r["p"]): r for r in mwpm}
    t = {(r["d"], r["p"]): r for r in trivial} if trivial else {}
    by_cfg: dict[tuple[int, float], dict] = {}
    for r in neural:
        by_cfg.setdefault((r["d"], r["p"]), {})[r["model"]] = r

    print("REGIME A  uniform circuit-level noise, the control")
    print("=" * 96)
    header = f"{'d':>2} {'p':>7} {'trivial':>9} {'MWPM':>9} {'mlp':>9} {'convgru':>9} {'gnn':>9}  best vs MWPM"
    print(header)
    print("-" * 96)

    for key in sorted(by_cfg):
        d, p = key
        models = by_cfg[key]
        if len(models) < 3:
            continue
        mw = m.get(key)
        tv = t.get(key)
        best_name = min(models, key=lambda k: models[k]["logical_error_rate"])
        best = models[best_name]

        if mw is None:
            verdict = "no baseline"
        elif not separated(best, mw):
            verdict = f"{best_name} ties MWPM"
        elif best["logical_error_rate"] < mw["logical_error_rate"]:
            verdict = f"{best_name} beats MWPM {mw['logical_error_rate'] / best['logical_error_rate']:.2f}x"
        else:
            verdict = f"MWPM ahead {best['logical_error_rate'] / mw['logical_error_rate']:.2f}x"

        print(
            f"{d:>2} {p:>7.4f} "
            f"{tv['trivial_error_rate'] if tv else float('nan'):>9.5f} "
            f"{mw['logical_error_rate'] if mw else float('nan'):>9.5f} "
            f"{models['mlp']['logical_error_rate']:>9.5f} "
            f"{models['convgru']['logical_error_rate']:>9.5f} "
            f"{models['gnn']['logical_error_rate']:>9.5f}  {verdict}"
        )
    print()


def suppression() -> None:
    """Error suppression factor going from d=3 to d=5. Above 1 means the code is working."""
    mwpm = load("mwpm_baseline.json")
    neural = load("neural_regimeA.json")
    if not (mwpm and neural):
        return

    series: dict[str, dict[tuple[int, float], float]] = {"mwpm": {}}
    for r in mwpm:
        series["mwpm"][(r["d"], r["p"])] = r["logical_error_rate"]
    for r in neural:
        series.setdefault(r["model"], {})[(r["d"], r["p"])] = r["logical_error_rate"]

    ps = sorted({p for (_, p) in series["mwpm"]})
    names = [n for n in ("mwpm", "mlp", "convgru", "gnn") if n in series]

    print("ERROR SUPPRESSION  lambda = err(d=3) / err(d=5), above 1 means distance helps")
    print("=" * 60)
    print(f"{'p':>8}" + "".join(f"{n:>12}" for n in names))
    print("-" * 60)
    for p in ps:
        row = f"{p:>8.4f}"
        for n in names:
            a, b = series[n].get((3, p)), series[n].get((5, p))
            row += f"{a / b:>12.2f}" if a and b else f"{'--':>12}"
        print(row)
    print()


def regime_b_report() -> None:
    rows = load("regime_b.json")
    if not rows:
        print("regime B: no results yet\n")
        return

    print("REGIME B  total noise held constant, only its structure changes")
    print("=" * 104)
    by: dict[tuple[int, str], dict] = {}
    for r in rows:
        by.setdefault((r["d"], r["noise"]), {})[r["decoder"]] = r

    order = ["trivial", "mwpm_true", "mwpm_misspecified", "mlp", "convgru", "gnn"]
    print(f"{'d':>2} {'noise':>16}" + "".join(f"{n:>13}" for n in order) + "  best NN vs mis-spec")
    print("-" * 104)
    for key in sorted(by, key=lambda k: (k[0], k[1])):
        d, noise = key
        got = by[key]
        line = f"{d:>2} {noise:>16}"
        for n in order:
            line += f"{got[n]['logical_error_rate']:>13.5f}" if n in got else f"{'--':>13}"
        nets = {k: v for k, v in got.items() if k in ("mlp", "convgru", "gnn")}
        if nets and "mwpm_misspecified" in got:
            best = min(nets.values(), key=lambda r: r["logical_error_rate"])
            mis = got["mwpm_misspecified"]
            if not separated(best, mis):
                line += "   tie"
            else:
                ratio = mis["logical_error_rate"] / best["logical_error_rate"]
                line += f"   {'NN' if ratio > 1 else 'MWPM'} by {max(ratio, 1 / ratio):.2f}x"
        print(line)
    print()


def figure() -> None:
    rows = load("regime_b.json")
    if not rows:
        return
    FIGS.mkdir(exist_ok=True)

    by: dict[tuple[int, str], dict] = {}
    for r in rows:
        by.setdefault((r["d"], r["noise"]), {})[r["decoder"]] = r
    distances = sorted({d for d, _ in by})

    fig, axes = plt.subplots(1, len(distances), figsize=(6 * len(distances), 4.5), squeeze=False)
    for ax, d in zip(axes[0], distances):
        noises = [n for (dd, n) in sorted(by) if dd == d]
        x = range(len(noises))
        for decoder, style in (
            ("mwpm_true", dict(marker="o", color="#1D9E75", label="MWPM, true model")),
            ("mwpm_misspecified", dict(marker="s", color="#D85A30", label="MWPM, mis-specified")),
        ):
            y = [by[(d, n)][decoder]["logical_error_rate"] for n in noises if decoder in by[(d, n)]]
            if y:
                ax.plot(list(x)[: len(y)], y, **style)
        best = []
        for n in noises:
            nets = [v for k, v in by[(d, n)].items() if k in ("mlp", "convgru", "gnn")]
            if nets:
                best.append(min(r["logical_error_rate"] for r in nets))
        if best:
            ax.plot(list(x)[: len(best)], best, marker="^", color="#7F77DD", label="best neural")
        ax.set_xticks(list(x))
        ax.set_xticklabels(noises, rotation=30, ha="right", fontsize=8)
        ax.set_yscale("log")
        ax.set_title(f"distance {d}")
        ax.set_ylabel("logical error rate")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)

    fig.suptitle("Decoder performance as noise departs from the matching model\n"
                 "(total noise held constant across settings)", fontsize=11)
    fig.tight_layout()
    out = FIGS / "regime_b_gap.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    regime_a_table()
    suppression()
    regime_b_report()
    figure()
