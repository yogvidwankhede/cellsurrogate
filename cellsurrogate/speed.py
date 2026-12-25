"""Time the simulators and the surrogate on one CPU thread.
Writes speed.json to the config's output folder."""
import json
import os
import platform
import subprocess
import time

import numpy as np

from . import config as configuration
from .models import Ensemble
from .physics import Depletion
from .simulate import Simulator, dataset, sample


def per_call(function, arguments, repeats):
    """Median seconds per call over several passes, after one warm-up call."""
    function(arguments[0])
    passes = []
    for _ in range(repeats):
        start = time.perf_counter()
        for a in arguments:
            function(a)
        passes.append((time.perf_counter() - start) / len(arguments))
    return float(np.median(passes))


def chip():
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or platform.machine()


def main():
    config = configuration.from_command_line(__doc__.splitlines()[0])
    cells, repeats = config["speed"]["cells"], config["speed"]["repeats"]
    x = sample(cells, config["data_seeds"]["test"])
    results = {"cpu": chip(), "threads": 1, "cells": cells, "repeats": repeats,
               "load_average_at_start": os.getloadavg()[0], "seconds_per_cell": {}}
    seconds = results["seconds_per_cell"]
    for name in ("SPMe", "DFN"):
        start = time.perf_counter()
        sim = Simulator(name)
        sim.run(x[0])
        results[f"{name.lower()}_setup_and_first_solve_seconds"] = time.perf_counter() - start
        seconds[name.lower()] = per_call(sim.run, x, repeats)
        # The solver's own multi-input call: all cells in one request, sharing setup.
        inputs = [sim.inputs(row) for row in x]
        horizon = 1.3 * 3600 / x[:, 0].min()
        batched = []
        for _ in range(repeats):
            start = time.perf_counter()
            sim.sim.solve([0, horizon], inputs=inputs)
            batched.append((time.perf_counter() - start) / cells)
        seconds[f"{name.lower()}_batched"] = float(np.median(batched))
    train_x, train_y, _ = dataset(
        Simulator(), sample(config["sizes"]["train"], config["data_seeds"]["train"]))
    start = time.perf_counter()
    model = Ensemble(**config["ensemble"]).fit(train_x, train_y)
    results["training_seconds"] = time.perf_counter() - start
    physics = Depletion()
    seconds["ensemble_single"] = per_call(lambda row: model.predict(row[None]), x, repeats)
    seconds["ensemble_batched"] = per_call(model.predict, [x] * 20, repeats) / cells
    seconds["depletion_check_single"] = per_call(lambda row: physics.margin(row[None]), x, repeats)
    seconds["depletion_check_batched"] = per_call(physics.margin, [x] * 5, repeats) / cells
    results["speedup_over_spme"] = {
        "single": seconds["spme"] / seconds["ensemble_single"],
        "single_with_check": seconds["spme"]
        / (seconds["ensemble_single"] + seconds["depletion_check_single"]),
        "batched": seconds["spme_batched"] / seconds["ensemble_batched"],
        "batched_with_check": seconds["spme_batched"]
        / (seconds["ensemble_batched"] + seconds["depletion_check_batched"])}
    results["load_average_at_end"] = os.getloadavg()[0]
    print(json.dumps(results, indent=1))
    configuration.write(config, "speed", results)


if __name__ == "__main__":
    main()
