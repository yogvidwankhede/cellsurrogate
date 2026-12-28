"""Write the result tables in README.md and REPORT.md from the committed JSON.

Tables live between <!-- table:name --> and <!-- /table --> markers. ``--check`` exits non-zero
if a document no longer matches the results, which is what the tests and CI run.
"""
import json
import re
import sys

import numpy as np

from .simulate import COLLAPSE_AH

DOCUMENTS = ("README.md", "REPORT.md")


def load(name):
    with open(f"results/{name}.json") as f:
        return json.load(f)


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def mv(value):
    return f"{value:.2f}" if value < 1 else f"{value:.1f}" if value < 100 else f"{value:.0f}"


def pct(value):
    return "n/a" if value is None else f"{100 * value:.0f}%"


MODELS = {"nearest_neighbour": "Nearest neighbour", "quadratic_ridge": "Quadratic ridge",
          "kernel_ridge": "Kernel ridge (Matern 5/2)", "mlp_ensemble": "MLP ensemble",
          "mlp_ensemble_physics": "MLP ensemble + physics inputs", "deeponet_ensemble": "DeepONet ensemble"}
SCORES = {"depletion_margin": "Depletion margin (physics)", "ensemble_disagreement": "Ensemble disagreement",
          "knn_distance": "Distance to training data (kNN)", "mahalanobis": "Mahalanobis distance",
          "c_rate_over_electrolyte": "Rate / electrolyte concentration", "c_rate": "Discharge rate alone"}
VARIANTS = {"default": "Default settings", "tight_tolerance": "Solver tolerances 1e-9",
            "scipy_solver": "SciPy BDF instead of SUNDIALS", "mesh_x2": "Mesh 2x (cell and particles)",
            "mesh_x4": "Mesh 4x through the cell, 2x particles", "cutoff_2.0V": "Lower cut-off 2.0 V",
            "cutoff_3.0V": "Lower cut-off 3.0 V", "floors_100x_lower": "PyBaMM concentration floors lower",
            "floors_higher": "PyBaMM concentration floors higher"}
STRATEGIES = {"random": "Random", "disagreement": "Ensemble disagreement",
              "physics_boundary": "Physics boundary", "random_physics_inputs": "Random, physics inputs"}


def tables():
    main, active, dfn, speed = (load(n) for n in ("surrogate", "active_learning", "dfn", "speed"))
    intervals = load("intervals")
    out = {}

    def row(label, key, fmt):
        v = intervals[key]
        return [label, fmt(v["value"]), f"{fmt(v['low'])} to {fmt(v['high'])}", str(v["n"])]

    def mv_unit(x):
        return f"{mv(x)} mV"

    def share(x):
        return f"{100 * x:.1f}%"

    out["headline"] = table(
        ["Quantity (surrogate: 5-member ensemble)", "Value", "95% interval", "Cells"],
        [row("Surrogate vs SPMe, in range (median curve error)", "test_median_mv", mv_unit),
         row("SPMe vs DFN, in range (median)", "spme_vs_dfn_in_range_median_mv", mv_unit),
         row("Faster rates: surrogate vs SPMe, cells SPMe does not collapse",
             "far_not_collapsed_median_mv", mv_unit),
         row("Faster rates: surrogate vs SPMe, cells SPMe collapses", "far_collapsed_median_mv", mv_unit),
         row("Faster rates: share of cells that collapse in SPMe", "dfn_cells_collapse_spme", share),
         row("Faster rates: share of the same cells that collapse in DFN", "dfn_cells_collapse_dfn",
             share),
         row("Physics check: AUROC for SPMe collapse", "depletion_auroc", lambda x: f"{x:.4f}"),
         row("Physics check: SPMe collapses caught", "collapse_recall", share),
         row("Physics check: false alarms", "collapse_false_alarm", share),
         row("90% bands: coverage of SPMe, in range", "coverage_in_range", share),
         row("90% bands: coverage of SPMe, faster rates", "coverage_far", share)])
    out["accuracy"] = table(
        ["Model", "In range: median", "In range: p95", "Faster: median", "Faster: p95",
         "Faster, collapsed cells: median"],
        [[MODELS.get(key, key)] + [mv(scores[part][f"voltage_rmse_mv_{stat}"]) for part, stat in (
            ("test", "median"), ("test", "p95"), ("far", "median"), ("far", "p95"),
            ("far_collapsed", "median"))] for key, scores in main["accuracy"].items()])
    detection = main["detection"]
    out["auroc"] = table(
        ["Warning signal", "AUROC, collapse", f"AUROC, error > {detection['bad_curve_threshold_mv']:.0f} mV"],
        [[label, f"{detection['auroc'][key]['collapse']:.3f}", f"{detection['auroc'][key]['bad_curve']:.3f}"]
         for key, label in ((k, SCORES.get(k, k)) for k in detection["auroc"])]
        + [[f"Classifier trained on {m} labelled faster cells", f"{v['auroc_median']:.3f}", ""]
           for m, v in detection["supervised_classifier"].items()])
    out["abstention"] = table(
        ["Abstain when", "Abstains, in range", "Abstains, faster", "Collapses caught",
         "False alarms", "p95 error on accepted (mV)"],
        [[SCORES.get(key, key), pct(a["in_range_abstain_fraction"]), pct(a["far_abstain_fraction"]),
          pct(a["collapse"]["recall"]), pct(a["collapse"]["false_alarm_rate"]),
          "none accepted" if a["accepted_rmse_mv_p95"] is None else mv(a["accepted_rmse_mv_p95"])]
         for key, a in detection["abstention"].items()])
    conformal = main["conformal"]
    split, shift = conformal["split"], conformal["shift_inside_support"]

    def band(setting, method, b):
        return [setting, method, pct(b["coverage"]), mv(b["half_width_mv_median"])]

    out["conformal"] = table(
        ["Setting", "Method", "Coverage (nominal 90%)", "Median half-width (mV)"],
        [band("In range", "split", split["in_range"]),
         band("Tilted within range", "split", shift["split"]),
         band("Tilted within range", "weighted", shift["weighted"]),
         band("Faster rates", "split", split["far"]),
         band("Faster rates, after physics abstention", "split", split["far_after_abstention"]),
         ["Faster rates", "weighted", f"trivial: {pct(conformal['weighted_on_far_infinite_fraction'])} "
          "of bands are infinite", "infinite"]])

    def width(value):
        return "infinite" if value is None else mv(value)

    out["recalibration"] = table(
        ["Labelled faster cells", "Quantile", "Coverage", "Coverage, collapsed",
         "Half-width, physics-safe (mV)", "Half-width, physics-depleted (mV)", "Draws with infinite bands"],
        [[m, label, pct(r[key]["coverage"]), pct(r[key]["coverage_collapsed"]),
          width(r[key]["half_width_mv_physics_safe"]), width(r[key]["half_width_mv_physics_depleted"]),
          pct(r[key]["infinite_fraction"])]
         for m, r in conformal["recalibration"].items()
         for key, label in (("pooled", "one"), ("by_physics_group", "per physics group"))])
    out["active"] = table(
        ["Acquisition", "Labels", "Faster: median (mV)", "Faster: p95 (mV)", "Collapsed: median (mV)",
         "Collapse recall of the surrogate"],
        [[STRATEGIES.get(key, key), f"{s['budget']:.0f}", mv(s["far_median_mv"]), mv(s["far_p95_mv"]),
          mv(s["collapsed_median_mv"]), pct(s["collapse_recall"])]
         for key, steps in active["runs"].items() for s in steps
         if s["budget"] in (0, 100, 400)])
    out["dfn"] = table(
        ["", "In range", "Faster rates"],
        [[label] + [f"{mv(dfn[p][key]['median'])} / {mv(dfn[p][key]['p95'])}" for p in ("in_range", "far")]
         for label, key in (("SPMe vs DFN, mV (median / p95)", "spme_vs_dfn_rmse_mv"),
                            ("Surrogate vs SPMe, mV", "surrogate_vs_spme_rmse_mv"),
                            ("Surrogate vs DFN, mV", "surrogate_vs_dfn_rmse_mv"))]
        + [["Collapsed cells: SPMe / DFN / both"] + [
            f"{c['spme']} / {c['dfn']} / {c['both']}"
            for c in (dfn[p]["collapse"] for p in ("in_range", "far"))],
           ["Cells compared"] + [str(dfn[p]["n"]) for p in ("in_range", "far")]])
    checked = dfn["mesh_check"]

    def spread(key, field, fmt):
        values = [r[key][field] for r in checked]
        return f"{fmt(min(values))} to {fmt(max(values))}" if values else "n/a"

    out["mesh"] = table(
        [f"{len(checked)} cells only SPMe collapses", "Capacity (Ah)", "Lowest electrolyte / initial"],
        [[label, spread(key, "capacity_ah", lambda v: f"{v:.2f}"),
          spread(key, "lowest_electrolyte_ratio", lambda v: f"{round(v, 3) + 0.0:.3f}")]
         for label, key in (("SPMe, default mesh", "spme_default"), ("SPMe, 3x mesh", "spme_fine"),
                            ("DFN, default mesh", "dfn_default"), ("DFN, 3x mesh", "dfn_fine"))])
    robust = load("robustness")

    def count(variant, model):
        m = variant.get(model)
        return "not run" if m is None else f"{m['collapsed']} of {m['n']}"

    def flips(m):
        return "" if m is None else f"+{m['newly_collapsed']} / -{m['no_longer_collapsed']}"

    out["robustness"] = table(
        ["Setting", "SPMe collapses", "DFN collapses", "Both collapse", "SPMe cells that change side",
         "DFN cells that change side"],
        [[VARIANTS.get(key, key), count(v, "spme"), count(v, "dfn"),
          str(v["paired"]["both_collapsed"]) if "paired" in v else "", flips(v.get("spme")),
          flips(v.get("dfn"))] for key, v in robust["variants"].items()])
    out["thresholds"] = table(
        ["Collapse defined as capacity below", "SPMe", "DFN", "Cells"],
        [[f"{t['capacity_ah']} Ah", str(t["spme"]), str(t["dfn"]),
          str(robust["variants"]["default"]["paired"]["n"])] for t in robust["thresholds"]])
    with np.load("results/raw/robustness.npz") as z:
        a, b = z["default/spme"], z["default/dfn"]
    solved = np.isfinite(b)
    out["dfn_on_collapses"] = table(
        ["DFN capacity (Ah, default settings)", "Cells", "Minimum", "5%", "Median", "95%", "Maximum"],
        [[label, str(int(mask.sum()))] + [f"{v:.2f}" for v in np.percentile(b[mask], [0, 5, 50, 95, 100])]
         for label, mask in (("Cells SPMe collapses", solved & (a < COLLAPSE_AH)),
                             ("Cells SPMe does not collapse", solved & (a >= COLLAPSE_AH)))])
    s = speed["seconds_per_cell"]

    def ms(value):
        return f"{1000 * value:.3f}"

    out["speed"] = table(
        ["", "One cell at a time (ms)", "Batched, per cell (ms)"],
        [["SPMe", ms(s["spme"]), ms(s["spme_batched"])], ["DFN", ms(s["dfn"]), ms(s["dfn_batched"])],
         ["Surrogate (5 members)", ms(s["ensemble_single"]), ms(s["ensemble_batched"])],
         ["Depletion check", ms(s["depletion_check_single"]), ms(s["depletion_check_batched"])],
         ["Speed-up over SPMe, surrogate alone", f"{speed['speedup_over_spme']['single']:.0f}x",
          f"{speed['speedup_over_spme']['batched']:.0f}x"],
         ["Speed-up over SPMe, check included", f"{speed['speedup_over_spme']['single_with_check']:.0f}x",
          f"{speed['speedup_over_spme']['batched_with_check']:.0f}x"]])
    return out


def render(text, built):
    def swap(match):
        return f"<!-- table:{match[1]} -->\n{built[match[1]]}\n<!-- /table -->"

    return re.sub(r"<!-- table:(\w+) -->.*?<!-- /table -->", swap, text, flags=re.S)


def main(check=False):
    built, stale = tables(), []
    for path in DOCUMENTS:
        with open(path) as f:
            text = f.read()
        new = render(text, built)
        if new != text:
            stale.append(path)
            if not check:
                with open(path, "w") as f:
                    f.write(new)
    if check and stale:
        sys.exit(f"tables out of date: {', '.join(stale)}")
    return stale


if __name__ == "__main__":
    main("--check" in sys.argv)
