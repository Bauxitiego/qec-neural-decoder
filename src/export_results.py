"""Freeze every result into one file the blog post and model card both read from.

Numbers in a blog post that were typed by hand drift from the numbers in the repo. This
writes a single `runs/RESULTS.json` plus a markdown summary generated from the actual run
files, so the post and the model card quote a generated artifact rather than someone's
memory of what the sweep said.

Every comparison here reports whether the Wilson intervals overlap. Two decoders whose
intervals overlap are reported as indistinguishable, never ranked.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
sys.path.insert(0, str(ROOT / "src"))

from circuits import DISTANCES, ERROR_RATES  # noqa: E402
from models import ARCHITECTURES  # noqa: E402
from noise import SWEEP  # noqa: E402


def load(name: str):
    path = RUNS / name
    return json.loads(path.read_text()) if path.exists() else None


def separated(a: dict, b: dict) -> bool:
    return a["ci_high"] < b["ci_low"] or b["ci_high"] < a["ci_low"]


def best_neural(rows: dict[str, dict]) -> tuple[str, dict] | None:
    nets = {k: v for k, v in rows.items() if k in ARCHITECTURES}
    if not nets:
        return None
    name = min(nets, key=lambda k: nets[k]["logical_error_rate"])
    return name, nets[name]


def build() -> dict:
    out: dict = {"regime_a": [], "regime_b": [], "device": [], "notes": []}

    mwpm = {(r["d"], r["p"]): r for r in (load("mwpm_baseline.json") or [])}
    trivial = {(r["d"], r["p"]): r for r in (load("gate2_trivial.json") or [])}

    by_cfg: dict[tuple, dict] = {}
    for r in load("neural_regimeA.json") or []:
        by_cfg.setdefault((r["d"], r["p"]), {})[r["model"]] = r
    for (d, p), rows in sorted(by_cfg.items()):
        pick = best_neural(rows)
        if not pick or (d, p) not in mwpm:
            continue
        name, best = pick
        m = mwpm[(d, p)]
        out["regime_a"].append({
            "d": d, "p": p,
            "trivial": trivial.get((d, p), {}).get("trivial_error_rate"),
            "mwpm": m["logical_error_rate"],
            **{k: v["logical_error_rate"] for k, v in rows.items()},
            "best_neural": name,
            "verdict": ("indistinguishable" if not separated(best, m)
                        else "neural" if best["logical_error_rate"] < m["logical_error_rate"]
                        else "mwpm"),
            "ratio_mwpm_over_neural": m["logical_error_rate"] / best["logical_error_rate"],
        })

    by_noise: dict[tuple, dict] = {}
    for r in load("regime_b.json") or []:
        by_noise.setdefault((r["d"], r["noise"]), {})[r["decoder"]] = r
    for (d, noise), rows in sorted(by_noise.items()):
        pick = best_neural(rows)
        if not pick or "mwpm_misspecified" not in rows:
            continue
        name, best = pick
        mis, true = rows["mwpm_misspecified"], rows.get("mwpm_true")
        entry = {
            "d": d, "noise": noise,
            "spread": rows[name].get("spread"), "crosstalk": rows[name].get("crosstalk"),
            "trivial": rows.get("trivial", {}).get("logical_error_rate"),
            "mwpm_true": true["logical_error_rate"] if true else None,
            "mwpm_misspecified": mis["logical_error_rate"],
            **{k: v["logical_error_rate"] for k, v in rows.items() if k in ARCHITECTURES},
            "best_neural": name,
            "verdict_vs_misspecified": ("indistinguishable" if not separated(best, mis)
                                        else "neural" if best["logical_error_rate"] < mis["logical_error_rate"]
                                        else "mwpm"),
            "ratio_misspecified_over_neural": mis["logical_error_rate"] / best["logical_error_rate"],
        }
        if true:
            entry["mismatch_penalty"] = mis["logical_error_rate"] / true["logical_error_rate"]
            entry["verdict_vs_true"] = ("indistinguishable" if not separated(best, true)
                                        else "neural" if best["logical_error_rate"] < true["logical_error_rate"]
                                        else "mwpm")
        out["regime_b"].append(entry)

    by_exp: dict[tuple, dict] = {}
    for r in load("google_device.json") or []:
        by_exp.setdefault((r["d"], r["rounds"]), {})[r["decoder"]] = r
    for (d, rounds), rows in sorted(by_exp.items()):
        pick = best_neural(rows)
        if not pick:
            continue
        name, best = pick
        entry = {"d": d, "rounds": rounds, "best_neural": name,
                 **{k: v["logical_error_rate"] for k, v in rows.items()}}
        if "pymatching" in rows:
            pm = rows["pymatching"]
            entry["verdict_vs_pymatching"] = (
                "indistinguishable" if not separated(best, pm)
                else "neural" if best["logical_error_rate"] < pm["logical_error_rate"] else "mwpm")
        out["device"].append(entry)

    # Expected totals derived from the same constants the sweeps iterate over, not hardcoded
    # numbers - a hardcoded "/24" silently goes stale the moment a fourth architecture joins
    # the comparison, which is exactly what happened here.
    a_done = len(load("neural_regimeA.json") or [])
    a_expected = len(DISTANCES) * len(ERROR_RATES) * len(ARCHITECTURES)
    b_done = len(load("regime_b.json") or [])
    b_expected = len(DISTANCES) * len(SWEEP) * (3 + len(ARCHITECTURES))  # 3 reference rows
    d_done = len(load("google_device.json") or [])
    out["completeness"] = {
        "regime_a": f"{a_done}/{a_expected}",
        "regime_b": f"{b_done}/{b_expected}",
        "device": f"{d_done} recorded",
    }
    return out


def to_markdown(res: dict) -> str:
    lines = ["# Results", "", "Generated by `src/export_results.py`. Do not edit by hand.", ""]
    lines += [f"Completeness: regime A {res['completeness']['regime_a']}, "
              f"regime B {res['completeness']['regime_b']}, "
              f"device {res['completeness']['device']}.", ""]

    arch_header = " | ".join(ARCHITECTURES)
    arch_cols = " | ".join("---" for _ in ARCHITECTURES)

    if res["regime_a"]:
        lines += ["## Regime A, uniform noise (the control)", "",
                  f"| d | p | trivial | MWPM | {arch_header} | winner |",
                  f"|---|---|---|---|{arch_cols}|---|"]
        for r in res["regime_a"]:
            archs = " | ".join(f"{r.get(a, float('nan')):.5f}" for a in ARCHITECTURES)
            lines.append(
                f"| {r['d']} | {r['p']:g} | {r.get('trivial', float('nan')):.5f} | "
                f"{r['mwpm']:.5f} | {archs} | {r['verdict']} |")
        lines.append("")

    if res["regime_b"]:
        lines += ["## Regime B, total noise held constant", "",
                  "| d | noise | MWPM true | MWPM mis-spec | penalty | best neural | vs mis-spec |",
                  "|---|---|---|---|---|---|---|"]
        for r in res["regime_b"]:
            pen = r.get("mismatch_penalty")
            true = r.get("mwpm_true")
            lines.append(
                f"| {r['d']} | `{r['noise']}` "
                f"| {('%.5f' % true) if true is not None else 'n/a'} "
                f"| {r['mwpm_misspecified']:.5f} "
                f"| {('%.2fx' % pen) if pen is not None else 'n/a'} "
                f"| {r[r['best_neural']]:.5f} ({r['best_neural']}) "
                f"| {r['verdict_vs_misspecified']} |"
            )
        lines.append("")

    if res["device"]:
        lines += ["## Real device, Google Sycamore", "",
                  "| d | rounds | trivial | pymatching | correlated | best neural | vs pymatching |",
                  "|---|---|---|---|---|---|---|"]
        for r in res["device"]:
            lines.append(
                f"| {r['d']} | {r['rounds']} | {r.get('trivial', float('nan')):.5f} | "
                f"{r.get('pymatching', float('nan')):.5f} | "
                f"{r.get('correlated_matching', float('nan')):.5f} | "
                f"{r[r['best_neural']]:.5f} ({r['best_neural']}) | "
                f"{r.get('verdict_vs_pymatching', 'n/a')} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    res = build()
    (RUNS / "RESULTS.json").write_text(json.dumps(res, indent=2))
    md = to_markdown(res)
    (ROOT / "notes" / "RESULTS.md").write_text(md)
    print(md)
    print(f"\nwrote {RUNS / 'RESULTS.json'} and {ROOT / 'notes' / 'RESULTS.md'}")
