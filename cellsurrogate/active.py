"""Which faster-rate cells are worth simulating? Active learning against random selection.

Starts from the in-range training set and adds labelled cells from a pool of faster discharges.
Writes active_learning.json and raw/active_learning.npz to the config's output folder.

To try an acquisition function, add an entry to STRATEGIES: it scores the free pool cells and the
highest scores are simulated next.
"""
import os
import time

import numpy as np

from . import config as configuration
from .experiment import curve_rmse_mv, physics_features
from .models import Ensemble
from .physics import Depletion
from .simulate import COLLAPSE_AH, FAR_HIGH, FAR_LOW, HIGH, LOW, POINTS, Simulator, dataset, sample


# name -> (score function (model, pool inputs, physics, rng) -> larger is simulated first,
#          whether the surrogate also gets the physics inputs)
def _random(model, x, physics, rng):
    return rng.random(len(x))


def _disagreement(model, x, physics, rng):
    return model.predict(x)[1][:, :POINTS].max(1)


def _physics_boundary(model, x, physics, rng):
    return -np.abs(physics.margin(x))  # nearest the predicted onset of depletion


STRATEGIES = {"random": (_random, False), "disagreement": (_disagreement, False),
              "physics_boundary": (_physics_boundary, False), "random_physics_inputs": (_random, True)}


def measure(error, pred, y):
    collapsed, flagged = y[:, -1] < COLLAPSE_AH, pred[:, -1] < COLLAPSE_AH
    return {"far_median_mv": float(np.median(error)), "far_p95_mv": float(np.percentile(error, 95)),
            "collapsed_median_mv": float(np.median(error[collapsed])),
            "not_collapsed_median_mv": float(np.median(error[~collapsed])),
            "collapse_recall": float(flagged[collapsed].mean()),
            "collapse_false_alarm": float(flagged[~collapsed].mean())}


def main():
    config = configuration.from_command_line(__doc__.splitlines()[0])
    settings, sizes, seeds = config["active"], config["sizes"], config["data_seeds"]
    physics, sim, start = Depletion(), Simulator(), time.time()
    data = {name: dataset(sim, sample(n, seed, low, high))[:2] for name, n, seed, low, high in (
        ("train", sizes["train"], seeds["train"], LOW, HIGH),
        ("test", sizes["test"], seeds["test"], LOW, HIGH),
        ("far", sizes["far"], seeds["far"], FAR_LOW, FAR_HIGH),
        ("pool", settings["pool"], settings["pool_seed"], FAR_LOW, FAR_HIGH))}
    pool_x, pool_y = data["pool"]
    budgets, raw = settings["budgets"], {}
    results = {"budgets": budgets, "seeds": settings["seeds"], "epochs": settings["epochs"],
               "pool": len(pool_x), "runs": {}}
    for strategy in settings["strategies"]:
        acquire, use_physics = STRATEGIES[strategy]
        runs = []
        for seed in settings["seeds"]:
            rng = np.random.default_rng(seed)
            taken = np.zeros(len(pool_x), bool)
            steps, model = [], None
            for budget in budgets:
                extra = budget - int(taken.sum())
                if extra:
                    free = np.flatnonzero(~taken)
                    score = acquire(model, pool_x[free], physics, rng)
                    taken[free[np.argsort(-score, kind="stable")[:extra]]] = True
                x = np.concatenate([data["train"][0], pool_x[taken]])
                y = np.concatenate([data["train"][1], pool_y[taken]])
                model = Ensemble(seed=seed, features=physics_features(physics) if use_physics else None,
                                 **{**config["ensemble"], "epochs": settings["epochs"]}).fit(x, y)
                test_x, test_y = data["test"]
                far_x, far_y = data["far"]
                pred = model.predict(far_x)[0]
                error = curve_rmse_mv(far_y, pred)
                raw[f"{strategy}/seed{seed}/budget{budget}/far_rmse_mv"] = error
                raw[f"{strategy}/seed{seed}/budget{budget}/labelled_pool_rows"] = np.flatnonzero(taken)
                steps.append({"budget": budget, **measure(error, pred, far_y),
                              "in_range_median_mv": float(np.median(
                                  curve_rmse_mv(test_y, model.predict(test_x)[0]))),
                              "collapsed_labels": int((pool_y[taken, -1] < COLLAPSE_AH).sum())})
                print(f"[{time.time() - start:6.0f}s] {strategy} seed {seed} budget {budget}: "
                      f"p95 {steps[-1]['far_p95_mv']:.1f} mV", flush=True)
            runs.append(steps)
        results["runs"][strategy] = [
            {k: float(np.median([r[i][k] for r in runs])) for k in runs[0][i]}
            | {"far_p95_mv_range": [min(r[i]["far_p95_mv"] for r in runs),
                                    max(r[i]["far_p95_mv"] for r in runs)]}
            for i in range(len(budgets))]
        configuration.write(config, "active_learning", results)
        np.savez_compressed(os.path.join(config["output"], "raw", "active_learning.npz"),
                            **{k: np.asarray(v, np.float32) for k, v in raw.items()})


if __name__ == "__main__":
    main()
