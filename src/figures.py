"""Figures for the blog posts, generated from the real pipeline.

Every figure here is drawn from actual sampled data or the actual detector error model. None
of them are schematics of what the data might look like. That matters because the whole point
of the posts is that this problem has a shape people cannot picture, and a drawing of an
imagined shape would defeat it.

Output goes to figures/. Run after the gates pass.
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
    """What the input actually is: four real shots as [rounds, detectors] binary images.

    This is the figure I wanted when I started. Every explanation of surface code decoding
    describes the syndrome in words; almost none show one.
    """
    dets, obs = sample(cfg, shots=400, seed=3)
    series, mask = to_time_series(dets, cfg)
    widths = [len(g) for g in detector_rounds(cfg)]

    # Pick shots with some signal, and one flipped and one clean for contrast.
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
    fig.suptitle(f"Four real shots, distance {cfg.distance}, p={cfg.p:g}\n"
                 f"rounds are ragged: widths {widths}", fontsize=11)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(FIGS / "syndrome_shots.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("  syndrome_shots.png")


def fig_matching_graph(cfg: Config = Config(3, 3, 0.01)) -> None:
    """The graph matching actually decodes on, drawn from the real detector error model.

    Nodes are detectors placed by their true space-time coordinates. Edges are error
    mechanisms. One real shot's detection events are highlighted, which is what matching has
    to pair up.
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

    # Space-time layout: x from the spatial coordinate, y from the round.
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
    """How many detectors each error mechanism flips, and with what probability."""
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
    """The blind spot, shown as what matching is told versus what is true.

    Matching decodes on a graph whose edges are error mechanisms flipping exactly two
    detectors. A first attempt at this figure plotted detector-detector correlation under
    both regimes and showed almost nothing, because at matched total noise the base rate
    falls and the code's own geometry dominates the correlation either way. The mismatch is
    not visible in pairwise correlation; it is visible in the error model itself.

    Left: how many detectors each mechanism flips. Mechanisms above two have no single edge
    and must be decomposed. Both regimes have them, which is worth stating plainly: this is
    not a property unique to correlated noise, only one the correlated circuit has more of.

    Right: where the mismatch actually bites. The uniform model matching is handed assigns a
    handful of discrete probabilities. The correlated circuit's mechanisms are spread across
    orders of magnitude. Matching is solving the right problem with the wrong weights.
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
    # Shading marks mechanisms with no single edge. A text label here collided with the
    # tick labels at every placement tried, and the title already says it.
    ax1.set_xlabel("detectors flipped by one error mechanism")
    ax1.set_ylabel("mechanisms")
    ax1.set_xticks(range(1, top + 1))
    ax1.legend(frameon=False, fontsize=9, loc="upper left")
    ax1.set_title("Both regimes have mechanisms matching cannot\nrepresent exactly. Correlated noise has more.", fontsize=10)

    ax2.hist(np.log10(probs_a), bins=40, color=TEAL, alpha=0.75,
             label="uniform (regime A)", edgecolor="none")
    ax2.hist(np.log10(probs_b), bins=40, color=FIRED, alpha=0.65,
             label="correlated (regime B)", edgecolor="none")
    ax2.set_xlabel("log10 mechanism probability")
    ax2.set_ylabel("mechanisms")
    ax2.legend(frameon=False, fontsize=9)
    ax2.set_title("The actual mis-specification: matching is handed\nthe green weights while orange generated the data", fontsize=10)

    for ax in (ax1, ax2):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fig.suptitle(
        f"What matching is told versus what generated the data "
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
    print("generating figures from real data:")
    fig_syndrome()
    fig_matching_graph()
    fig_model_mismatch()
    fig_results()
    print(f"\nwrote to {FIGS}")


def fig_results() -> None:
    """The two figures post 3 is built around: the crossover and the budget curve."""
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
    ax1.set_title("Distance 3, total noise identical across every point", fontsize=10)
    ax1.legend(frameon=False, fontsize=9)
    ax1.grid(alpha=0.25, axis="y")

    # Colour encodes distance, which is the variable that matters here; marker encodes
    # architecture. A first version coloured by architecture and left distance to line style,
    # which made the legend unreadable at print size.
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
    ax2.set_title("Distance 5 is still improving where distance 3 has stopped", fontsize=10)
    ax2.legend(frameon=False, fontsize=8)
    ax2.grid(alpha=0.25, which="both")

    for ax in (ax1, ax2):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "results.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("  results.png")
