"""Draw every figure from the committed JSON results."""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter  # noqa: E402

from . import config as configuration  # noqa: E402
from .simulate import COLLAPSE_AH  # noqa: E402

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, MUTED = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                     "grid.color": "#e8e8e8", "grid.linewidth": 0.6, "lines.linewidth": 2,
                     "legend.frameon": False, "figure.dpi": 160, "savefig.bbox": "tight"})


OUTPUT = {"results": "results", "figures": "figures"}


def load(name):
    with open(f"{OUTPUT['results']}/{name}.json") as f:
        return json.load(f)


def save(figure, name):
    figure.savefig(f"{OUTPUT['figures']}/{name}.png", metadata={"Software": None})
    plt.close(figure)


def collapse_map(main):
    s = main["detection"]["scatter"]
    figure, axis = plt.subplots(figsize=(6, 3.4))
    axis.scatter(s["margin"], s["capacity_ah"], s=7, color=BLUE, alpha=0.55, linewidths=0)
    axis.axvline(0, color=INK, linewidth=1)
    axis.axhline(2.5, color=MUTED, linewidth=1, linestyle=":")
    axis.text(-0.1, 3.6, "left of the line:\nestimate says the\nelectrolyte runs out", ha="right",
              color=MUTED)
    axis.text(-0.42, 2.65, "half of nominal capacity", color=MUTED)
    axis.set_xlabel("depletion margin (lowest electrolyte concentration / initial), no simulation needed")
    axis.set_ylabel("capacity delivered in SPMe (Ah)")
    axis.set_title(f"{len(s['margin'])} cells at 1.5C to 2.5C, none seen in training", loc="left")
    save(figure, "collapse_map")


def risk_coverage(main):
    r = main["detection"]["risk_coverage"]
    x = 100 * np.array(r["accepted_fraction"])
    figure, axis = plt.subplots(figsize=(6, 3.4))
    for name, label, color in (("depletion_margin", "depletion margin (physics)", BLUE),
                               ("ensemble_disagreement", "ensemble disagreement", ORANGE),
                               ("knn_distance", "distance to training data", AQUA),
                               ("c_rate", "discharge rate alone", VIOLET)):
        axis.plot(x, 100 * np.array(r["bad_fraction"][name]), color=color, label=label)
    axis.set_xlabel("faster-rate cells accepted (%), least suspect first")
    axis.set_ylabel(f"accepted curves with error > {main['detection']['bad_curve_threshold_mv']:.0f} mV (%)")
    axis.set_title("Which warning signal to trust", loc="left")
    axis.legend()
    save(figure, "risk_coverage")


def recalibration(main):
    r = main["conformal"]["recalibration"]
    m = [int(k) for k in r]
    methods = (("pooled", "one quantile", ORANGE), ("by_physics_group", "one per physics group", BLUE))
    figure, axes = plt.subplots(1, 3, figsize=(9, 3))
    for axis, key, title in zip(axes, ("coverage", "coverage_collapsed"),
                                ("coverage, all faster cells", "coverage, collapsed cells"), strict=False):
        for name, label, color in methods:
            axis.plot(m, [100 * r[str(k)][name][key] for k in m], color=color, marker="o",
                      markersize=4, label=label)
        axis.axhline(90, color=MUTED, linewidth=1, linestyle=":")
        axis.set_ylim(45, 103)
        axis.set_title(title + " (%)", loc="left")
    short = {"pooled": "one quantile", "by_physics_group": "per group"}
    # The price of that coverage: band width, split by what the physics check says about the cell.
    for name, _, color in methods:
        for group, style in (("safe", "-"), ("depleted", "--")):
            width = [r[str(k)][name][f"half_width_mv_physics_{group}"] for k in m]
            axes[2].plot(m, [np.nan if w is None else w for w in width], color=color, linestyle=style,
                         marker="o", markersize=4, label=f"{short[name]}, {group}")
    axes[2].set_yscale("log")
    axes[2].set_title("median half-width (mV)", loc="left")
    axes[2].legend(fontsize=7, loc="center", bbox_to_anchor=(0.5, 0.67))
    for axis in axes:
        axis.set_xlabel("labelled cells used")
    axes[0].legend(loc="lower right")
    figure.tight_layout()
    save(figure, "recalibration")


def active_learning(active):
    budgets = active["budgets"]
    figure, axes = plt.subplots(1, 2, figsize=(7.5, 3.4))
    styles = (("random", "random", ORANGE), ("disagreement", "disagreement", AQUA),
              ("physics_boundary", "physics boundary", BLUE),
              ("random_physics_inputs", "random + physics inputs", VIOLET))
    for axis, key, title in zip(axes, ("far_p95_mv", "collapsed_median_mv"),
                                ("95th percentile error", "median error on collapsed cells"),
                                strict=True):
        for name, label, color in styles:
            axis.plot(budgets, [step[key] for step in active["runs"][name]], color=color,
                      marker="o", markersize=4, label=label)
        axis.set_yscale("log")
        axis.yaxis.set_major_locator(FixedLocator([50, 100, 200, 400, 800, 1600]))
        axis.yaxis.set_major_formatter(ScalarFormatter())
        axis.yaxis.set_minor_formatter(NullFormatter())
        axis.set_title(title + " (mV)", loc="left")
        axis.set_xlabel("faster-rate cells labelled")
    figure.tight_layout()
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncols=4,
                  bbox_to_anchor=(0.5, 0.02))
    save(figure, "active_learning")


def curves():
    """Faster-rate cells from raw/dfn.npz: the typical healthy one, SPMe-only collapse, both."""
    z = np.load(f"{OUTPUT['results']}/raw/dfn.npz")
    x, spme, dfn, pred = (z[f"far/{name}"] for name in ("inputs", "spme", "dfn", "surrogate"))
    dead_spme, dead_dfn = spme[:, -1] < COLLAPSE_AH, dfn[:, -1] < COLLAPSE_AH
    picks = []
    for title, mask in (("neither collapses", ~dead_spme & ~dead_dfn),
                        ("only SPMe collapses", dead_spme & ~dead_dfn),
                        ("both collapse", dead_spme & dead_dfn)):
        rows = np.flatnonzero(mask)
        if len(rows):  # the cell with the median DFN capacity of its group
            picks.append((title, rows[np.argsort(dfn[rows, -1])][len(rows) // 2]))
    figure, axes = plt.subplots(1, len(picks), figsize=(9, 3), squeeze=False, sharey=True)
    for axis, (title, i) in zip(axes[0], picks, strict=True):
        for values, label, color, style in ((spme, "SPMe (training source)", BLUE, "-"),
                                            (dfn, "DFN", AQUA, "-"), (pred, "surrogate", ORANGE, "--")):
            curve, capacity = values[i, :-1], values[i, -1]
            axis.plot(np.linspace(0, capacity, len(curve)), curve, color=color, label=label,
                      linestyle=style)
        axis.set_title(f"{title}\n{x[i, 0]:.2f}C, {x[i, 3]:.0f} mol/m³", loc="left")
        axis.set_xlabel("delivered capacity (Ah)")
    axes[0][0].set_ylabel("voltage (V)")
    axes[0][0].legend()
    figure.tight_layout()
    save(figure, "curves")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=configuration.DEFAULT)
    config = configuration.load(parser.parse_args().config)
    if config["output"] != "results":  # keep trial runs away from the committed figures
        OUTPUT.update(results=config["output"], figures=f"{config['output']}/figures")
    os.makedirs(OUTPUT["figures"], exist_ok=True)
    main_results = load("surrogate")
    collapse_map(main_results)
    risk_coverage(main_results)
    recalibration(main_results)
    active_learning(load("active_learning"))
    curves()


if __name__ == "__main__":
    main()
