"""95% intervals for the headline numbers, from the saved per-cell results. No simulation.

Medians and AUROC: percentile bootstrap over test cells. Proportions: Wilson score interval.
The intervals cover which cells were drawn, not a different training set or parameter set.
Reads the result JSON and raw/*.npz in the config's output folder and writes intervals.json.
"""
import json
import os

import numpy as np

from . import config as configuration
from . import detect
from .simulate import COLLAPSE_AH

RESAMPLES = 2000


def wilson(successes, n, z=1.959964):
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"value": float(p), "low": float(max(0.0, centre - half)),
            "high": float(min(1.0, centre + half)), "n": int(n)}


def bootstrap(statistic, n, seed=0):
    """statistic(rows) on the data and on resampled rows."""
    rng = np.random.default_rng(seed)
    draws = [statistic(rng.integers(0, n, n)) for _ in range(RESAMPLES)]
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return {"value": float(statistic(np.arange(n))), "low": float(low), "high": float(high), "n": int(n)}


def median_over_seeds(errors):
    """errors: (model seeds, cells). The reported statistic is the median of the per-seed medians."""
    return bootstrap(lambda rows: np.median(np.median(errors[:, rows], axis=1)), errors.shape[1])


def main():
    config = configuration.from_command_line(__doc__.splitlines()[0])
    out = config["output"]
    cells = np.load(os.path.join(out, "raw", "cells.npz"))
    dfn = np.load(os.path.join(out, "raw", "dfn.npz"))
    with open(os.path.join(out, "surrogate.json")) as f:
        main_results = json.load(f)

    def errors(part, model="mlp_ensemble"):
        return np.stack([cells[f"{part}/{model}/seed{s}/rmse_mv"] for s in config["model_seeds"]])

    collapsed = cells["far/capacity_ah"] < COLLAPSE_AH
    margin = -cells["far/score/depletion_margin"]
    flagged = margin <= 0
    results = {"resamples": RESAMPLES,
               "test_median_mv": median_over_seeds(errors("test")),
               "far_not_collapsed_median_mv": median_over_seeds(errors("far")[:, ~collapsed]),
               "far_collapsed_median_mv": median_over_seeds(errors("far")[:, collapsed]),
               "depletion_auroc": bootstrap(lambda rows: detect.auroc(-margin[rows], collapsed[rows]),
                                            len(margin)),
               "collapse_recall": wilson((flagged & collapsed).sum(), collapsed.sum()),
               "collapse_false_alarm": wilson((flagged & ~collapsed).sum(), (~collapsed).sum())}
    for name, block in (("coverage_in_range", main_results["conformal"]["split"]["in_range"]),
                        ("coverage_far", main_results["conformal"]["split"]["far"])):
        results[name] = wilson(round(block["coverage"] * block["n"]), block["n"])
    for part in ("in_range", "far"):
        truth, pred = dfn[f"{part}/dfn"], dfn[f"{part}/surrogate"]
        error = np.sqrt(np.mean((truth[:, :-1] - pred[:, :-1]) ** 2, axis=1)) * 1000
        results[f"surrogate_vs_dfn_{part}_median_mv"] = bootstrap(
            lambda rows, error=error: np.median(error[rows]), len(error))
    spme, fine = dfn["far/spme"], dfn["far/dfn"]
    results["dfn_cells_collapse_spme"] = wilson((spme[:, -1] < COLLAPSE_AH).sum(), len(spme))
    results["dfn_cells_collapse_dfn"] = wilson((fine[:, -1] < COLLAPSE_AH).sum(), len(fine))
    for part in ("in_range", "far"):
        gap = np.sqrt(np.mean((dfn[f"{part}/dfn"][:, :-1] - dfn[f"{part}/spme"][:, :-1]) ** 2,
                              axis=1)) * 1000
        results[f"spme_vs_dfn_{part}_median_mv"] = bootstrap(
            lambda rows, gap=gap: np.median(gap[rows]), len(gap))
    configuration.write(config, "intervals", results)


if __name__ == "__main__":
    main()
