"""Figures for the blog posts, generated from sampled data and from the detector error
model.

They are saved in figures/. The checks in baseline.py and label_check.py should be run
first.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from circuits import Config, build_circuit, detector_rounds, sample, to_time_series  # noqa: E402
from noise import NoiseB, calibrated_circuit  # noqa: E402

FIGS = Path(__file__).resolve().parent.parent / "figures"
INK = "#1a1a1a"
FIRED = "#D85A30"
QUIET = "#EDEAE3"
PAD = "#C9C4B8"
ACCENT = "#7F77DD"
TEAL = "#1D9E75"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


def fig_syndrome(cfg: Config = Config(5, 5, 0.005), n_shots: int = 4) -> None:
    """Detection events of four shots, as images with the shape [rounds, detectors]."""
    dets, obs = sample(cfg, shots=400, seed=3)
    series, mask = to_time_series(dets, cfg)
    widths = [len(g) for g in detector_rounds(cfg)]

    # Two shots without a logical flip and two with it, all of them with some events.
    weights = series.reshape(len(series), -1).sum(axis=1)
    flipped = np.flatnonzero((obs[:, 0] == 1) & (weights > 2))[:2]
    clean = np.flatnonzero((obs[:, 0] == 0) & (weights > 2))[:2]
    picks = np.concatenate([clean, flipped])[:n_shots]

    fig, axes = plt.subplots(1, len(picks), figsize=(2.5 * len(picks), 3.4), squeeze=False)
    for ax, idx in zip(axes[0], picks):
        img = np.full(series.shape[1:], 0.5)          # padding
        for t, w in enumerate(widths):
            img[t, :w] = series[idx, t, :w]
        ax.imshow(img, cmap=matplotlib.colors.ListedColormap([QUIET, PAD, FIRED]),
                  vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        ax.set_title(f"logical flip: {'yes' if obs[idx, 0] else 'no'}", fontsize=10)
        ax.set_xlabel("detector")
        ax.set_xticks([]); ax.set_yticks(range(series.shape[1]))
        ax.set_yticklabels(range(series.shape[1]))
    axes[0][0].set_ylabel("round")

    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec=INK, lw=0.4)
               for c in (QUIET, FIRED, PAD)]
    fig.legend(handles, ["quiet", "fired", "padding (no detector)"],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Four shots, distance {cfg.distance}, p={cfg.p:g}\n"
                 f"detectors in each round: {widths}", fontsize=11)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(FIGS / "syndrome_shots.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("  syndrome_shots.png")


def fig_matching_graph(cfg: Config = Config(3, 3, 0.01)) -> None:
    """Graph used by MWPM, from the detector error model.

    The nodes are the detectors, placed by their coordinates in space and time, and the
    edges are the error mechanisms. The detection events of one shot are marked.
    """
    circuit = build_circuit(cfg)
    dem = circuit.detector_error_model(decompose_errors=True)
    coords = circuit.get_detector_coordinates()

    edges = set()
    for instruction in dem.flattened():
        if instruction.type != "error":
            continue
        group: list[int] = []
        for target in instruction.targets_copy():
            if target.is_relative_detector_id():
                group.append(target.val)
            elif target.is_separator():
                if len(group) == 2:
                    edges.add(tuple(sorted(group)))
                group = []
        if len(group) == 2:
            edges.add(tuple(sorted(group)))

    # x is the spatial coordinate and y is the round.
    pos = {d: (c[0] + 0.35 * c[-1], -c[-1]) for d, c in coords.items()}

    dets, obs = sample(cfg, shots=300, seed=11)
    weights = dets.sum(axis=1)
    pick = int(np.flatnonzero((weights >= 3) & (weights <= 5))[0])
    fired = set(np.flatnonzero(dets[pick]).tolist())

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for a, b in edges:
        if a in pos and b in pos:
            ax.plot(*zip(pos[a], pos[b]), color="#BBB6AA", lw=0.9, zorder=1)
    for d, (x, y) in pos.items():
        on = d in fired
        ax.scatter([x], [y], s=95 if on else 45, zorder=3,
                   color=FIRED if on else "white", edgecolor=INK, linewidth=0.8)

    ax.set_xlabel("space")
    ax.set_ylabel("time (rounds)")
    ax.set_title(f"The decoding graph, distance {cfg.distance}\n"
                 f"{len(pos)} detectors, {len(edges)} error mechanisms; "
                 f"{len(fired)} fired in this shot", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [plt.Line2D([], [], marker="o", ls="", mfc=c, mec=INK, ms=8)
               for c in ("white", FIRED)]
    ax.legend(handles, ["quiet detector", "fired"], frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGS / "matching_graph.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("  matching_graph.png")


def _mechanism_sizes(circuit) -> tuple[list[int], list[float]]:
    """Number of detectors flipped by each error mechanism, and its probability."""
    dem = circuit.detector_error_model(decompose_errors=False)
    sizes, probs = [], []
    for instruction in dem.flattened():
        if instruction.type != "error":
            continue
        n = sum(1 for t in instruction.targets_copy() if t.is_relative_detector_id())
        if n:
            sizes.append(n)
            probs.append(instruction.args_copy()[0])
    return sizes, probs


def fig_model_mismatch(cfg: Config = Config(3, 3, 0.005)) -> None:
    """Comparison between the noise model given to MWPM and the one that generates the data.

    Left: number of detectors flipped by each mechanism. A mechanism with more than two
    detectors is not an edge of the graph and has to be decomposed. Both regimes have this
    type of mechanism, and the correlated circuit has more.

    Right: probabilities of the mechanisms. In the uniform model they have a few different
    values, and in the correlated circuit they cover several orders of magnitude.
    """
    strong = NoiseB(1.75, 0.0015)
    circ_b, scale = calibrated_circuit(cfg, strong)
    sizes_a, probs_a = _mechanism_sizes(build_circuit(cfg))
    sizes_b, probs_b = _mechanism_sizes(circ_b)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))

    top = max(max(sizes_a), max(sizes_b))
    bins = np.arange(0.5, top + 1.5)
    for sizes, label, colour, off in ((sizes_a, "uniform (regime A)", TEAL, -0.18),
                                      (sizes_b, "correlated (regime B)", FIRED, 0.18)):
        counts, _ = np.histogram(sizes, bins=bins)
        ax1.bar(np.arange(1, top + 1) + off, counts, width=0.36,
                color=colour, edgecolor=INK, linewidth=0.5, label=label)
    ax1.axvspan(2.5, top + 0.6, color="#F3E7E2", zorder=0)
    # The shaded area marks the mechanisms with more than two detectors.
    ax1.set_xlabel("detectors flipped by one error mechanism")
    ax1.set_ylabel("mechanisms")
    ax1.set_xticks(range(1, top + 1))
    ax1.legend(frameon=False, fontsize=9, loc="upper left")
    ax1.set_title("Detectors flipped by each mechanism", fontsize=10)

    ax2.hist(np.log10(probs_a), bins=40, color=TEAL, alpha=0.75,
             label="uniform (regime A)", edgecolor="none")
    ax2.hist(np.log10(probs_b), bins=40, color=FIRED, alpha=0.65,
             label="correlated (regime B)", edgecolor="none")
    ax2.set_xlabel("log10 mechanism probability")
    ax2.set_ylabel("mechanisms")
    ax2.legend(frameon=False, fontsize=9)
    ax2.set_title("Probability of the mechanisms", fontsize=10)

    for ax in (ax1, ax2):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fig.suptitle(
        f"Uniform and correlated noise models "
        f"(base rate scaled x{scale:.2f} so total noise matches)", fontsize=11)
    fig.tight_layout(rect=[0, 0.06, 1, 0.90])
    fig.savefig(FIGS / "model_mismatch.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    over2_a = sum(1 for s in sizes_a if s > 2)
    over2_b = sum(1 for s in sizes_b if s > 2)
    print(f"  model_mismatch.png  (mechanisms flipping >2 detectors: "
          f"uniform {over2_a}, correlated {over2_b})")


if __name__ == "__main__":
    FIGS.mkdir(exist_ok=True)
    print("generating figures:")
    fig_syndrome()
    fig_matching_graph()
    fig_model_mismatch()
    fig_results()
    print(f"\nwrote to {FIGS}")


def fig_results() -> None:
    """Figures of the third post: effect of the noise model and of the number of training
    shots.
    """
    import json
    res = json.loads((Path(__file__).resolve().parent.parent / "runs" / "RESULTS.json").read_text())
    probe = json.loads((Path(__file__).resolve().parent.parent / "runs" / "budget_probe.json").read_text())

    order = ["s0_x0", "s1_x0", "s1.75_x0", "s0_x0.0005", "s1_x0.0005", "s1.75_x0.0015"]
    labels = ["uniform", "spread\n1.0", "spread\n1.75", "crosstalk", "spread +\ncrosstalk",
              "strong\nboth"]
    rows = {r["noise"]: r for r in res["regime_b"] if r["d"] == 3}
    xs = [i for i, n in enumerate(order) if n in rows]
    true = [rows[order[i]]["mwpm_true"] for i in xs]
    mis = [rows[order[i]]["mwpm_misspecified"] for i in xs]
    net = [rows[order[i]][rows[order[i]]["best_neural"]] for i in xs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(xs, mis, "s-", color=FIRED, label="matching, wrong noise model", ms=7)
    ax1.plot(xs, true, "o-", color=TEAL, label="matching, true noise model", ms=7)
    ax1.plot(xs, net, "^--", color=ACCENT, label="neural decoder (no model)", ms=8)
    ax1.set_xticks(xs); ax1.set_xticklabels([labels[i] for i in xs], fontsize=8)
    ax1.set_ylabel("logical error rate")
    ax1.set_title("Distance 3, same total noise", fontsize=10)
    ax1.legend(frameon=False, fontsize=9)
    ax1.grid(alpha=0.25, axis="y")

    # The colour is the distance and the marker is the architecture.
    for d, colour in ((3, TEAL), (5, FIRED)):
        for arch, mark in (("mlp", "o"), ("convgru", "s")):
            pts = sorted([r for r in probe if r["d"] == d and r["arch"] == arch],
                         key=lambda r: r["n_train"])
            if pts:
                ax2.plot([r["n_train"] for r in pts], [r["ratio_to_mwpm"] for r in pts],
                         marker=mark, ls="-", color=colour, ms=6,
                         label=f"distance {d}, {arch}")
    ax2.axhline(1.0, color=INK, lw=0.8, ls=":")
    ax2.text(1.3e5, 1.08, "parity with matching", fontsize=8, color=INK)
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlabel("training shots"); ax2.set_ylabel("error rate / matching")
    ax2.set_title("Ratio to matching and training shots", fontsize=10)
    ax2.legend(frameon=False, fontsize=8)
    ax2.grid(alpha=0.25, which="both")

    for ax in (ax1, ax2):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "results.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("  results.png")
