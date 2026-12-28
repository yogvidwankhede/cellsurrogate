"""Is the SPMe versus DFN disagreement an artefact of the numerics or of the voltage cut-off?

Re-runs the same faster-rate cells under each variant in the config: solver, tolerances, mesh,
lower voltage cut-off and PyBaMM's internal floors on electrolyte concentration.

Writes robustness.json and raw/robustness.npz to the config's output folder.
"""
import json
import os
from contextlib import contextmanager

import numpy as np
import pybamm

from . import config as configuration
from .simulate import CAPACITY_AH, COLLAPSE_AH, FAR_HIGH, FAR_LOW, Simulator, sample

MODELS = ("SPMe", "DFN")
THRESHOLDS_AH = (0.5, 1.5, 2.5, 3.5, 4.0)


@contextmanager
def floors(values):
    """Temporarily override pybamm.settings.tolerances, which clip concentrations near zero."""
    saved = dict(pybamm.settings.tolerances)
    pybamm.settings.tolerances = {**saved, **values}
    try:
        yield
    finally:
        pybamm.settings.tolerances = saved


def run(model, x, floor=None, **options):
    """Delivered capacity (NaN if the solve failed) and what ended each discharge."""
    capacity, ended = np.full(len(x), np.nan), {}
    with floors(floor or {}):
        sim = Simulator(model, **options)
        for i, row in enumerate(x):
            try:
                solution = sim.sim.solve([0, 1.3 * 3600 / float(row[0])], inputs=sim.inputs(row))
            except pybamm.SolverError:
                ended["solver failed"] = ended.get("solver failed", 0) + 1
                continue
            capacity[i] = float(row[0]) * CAPACITY_AH * float(solution.t[-1]) / 3600
            ended[solution.termination] = ended.get(solution.termination, 0) + 1
    return capacity, ended


def compare(capacity, default):
    """One variant of one model against the default settings, on cells both solved."""
    both = np.isfinite(capacity) & np.isfinite(default)
    collapsed, before = capacity[both] < COLLAPSE_AH, default[both] < COLLAPSE_AH
    change = np.abs(capacity[both] - default[both])
    return {"n": int(np.isfinite(capacity).sum()), "failed": int((~np.isfinite(capacity)).sum()),
            "collapsed": int(collapsed.sum()), "newly_collapsed": int((collapsed & ~before).sum()),
            "no_longer_collapsed": int((before & ~collapsed).sum()),
            "median_change_ah": float(np.median(change)), "max_change_ah": float(change.max())}


def main():
    config = configuration.from_command_line(__doc__.splitlines()[0])
    settings = config["robustness"]
    x = sample(config["fidelity_cells"], config["data_seeds"]["far"], FAR_LOW, FAR_HIGH)
    capacity, results, raw = {}, {"cells": len(x), "variants": {}}, {"inputs": x}
    for name, options in settings.items():
        options, part = dict(options), {}
        models = options.pop("models", MODELS)
        for model in models:
            values, ended = run(model, x, **options)
            capacity[name, model] = raw[f"{name}/{model.lower()}"] = values
            part[model.lower()] = {**compare(values, capacity["default", model]), "ended_by": ended}
        if set(models) == set(MODELS):
            a, b = capacity[name, "SPMe"], capacity[name, "DFN"]
            both = np.isfinite(a) & np.isfinite(b)
            part["paired"] = {"n": int(both.sum()),
                              "spme_collapsed": int((a[both] < COLLAPSE_AH).sum()),
                              "dfn_collapsed": int((b[both] < COLLAPSE_AH).sum()),
                              "both_collapsed": int(((a[both] < COLLAPSE_AH)
                                                     & (b[both] < COLLAPSE_AH)).sum())}
        results["variants"][name] = part
        print(name, json.dumps(part), flush=True)
    a, b = capacity["default", "SPMe"], capacity["default", "DFN"]
    both = np.isfinite(a) & np.isfinite(b)
    results["thresholds"] = [{"capacity_ah": t, "spme": int((a[both] < t).sum()),
                              "dfn": int((b[both] < t).sum())} for t in THRESHOLDS_AH]
    gap = b[both & (a < COLLAPSE_AH)] - a[both & (a < COLLAPSE_AH)]
    results["spme_collapses"] = {"n": len(gap), "dfn_minus_spme_ah": {
        q: float(np.percentile(gap, p)) for q, p in (("p05", 5), ("median", 50), ("p95", 95))}
        if len(gap) else None}
    np.savez_compressed(os.path.join(config["output"], "raw", "robustness.npz"), **raw)
    configuration.write(config, "robustness", results)


if __name__ == "__main__":
    main()
