"""Generate simulations, train surrogates, and test inside and outside the training range."""
import json
import time

import numpy as np

from .models import Ensemble, conformal_scale, covered, nearest_neighbour, quadratic_ridge
from .simulate import CAPACITY_AH, HIGH, LOW, POINTS, Simulator, sample


def dataset(sim, x):
    rows, kept, failed = [], [], 0
    for row in x:
        try:
            voltage, capacity = sim.run(row)
        except Exception:
            failed += 1
            continue
        rows.append(np.append(voltage, capacity))
        kept.append(row)
    return np.array(kept), np.array(rows), failed


def score(truth, pred):
    error_v = truth[:, :POINTS] - pred[:, :POINTS]
    per_curve = np.sqrt(np.mean(error_v ** 2, axis=1)) * 1000
    return {"voltage_rmse_mv_median": float(np.median(per_curve)),
            "voltage_rmse_mv_p95": float(np.percentile(per_curve, 95)),
            "capacity_mae_ah": float(np.mean(np.abs(pred[:, -1] - truth[:, -1]))),
            "capacity_mae_percent": float(np.mean(np.abs(pred[:, -1] - truth[:, -1]) / truth[:, -1]) * 100)}


def main():
    sim = Simulator()
    out_low, out_high = LOW.copy(), HIGH.copy()
    out_low[0], out_high[0] = 1.5, 2.5
    start = time.time()
    train_x, train_y, f1 = dataset(sim, sample(2000, 1))
    cal_x, cal_y, f2 = dataset(sim, sample(300, 2))
    test_x, test_y, f3 = dataset(sim, sample(500, 3))
    far_x, far_y, f4 = dataset(sim, sample(500, 4, out_low, out_high))
    generation = time.time() - start
    per_simulation = generation / (len(train_x) + len(cal_x) + len(test_x) + len(far_x))

    model = Ensemble().fit(train_x, train_y)
    cal_mean, cal_spread = model.predict(cal_x)
    factor = conformal_scale(cal_y[:, :POINTS], cal_mean[:, :POINTS], cal_spread[:, :POINTS])

    results = {"simulations": {"train": len(train_x), "calibration": len(cal_x), "test": len(test_x),
                               "out_of_range": len(far_x), "failed": f1 + f2 + f3 + f4}}
    for name, x, y in [("in_range", test_x, test_y), ("out_of_range", far_x, far_y)]:
        mean, spread = model.predict(x)
        results[name] = {
            "nearest_neighbour": score(y, nearest_neighbour(train_x, train_y, x)),
            "quadratic_ridge": score(y, quadratic_ridge(train_x, train_y, x)),
            "neural_ensemble": score(y, mean),
            "curve_coverage_at_nominal_90": covered(y[:, :POINTS], mean[:, :POINTS], spread[:, :POINTS], factor),
        }
    mean, _ = model.predict(far_x)
    collapsed = far_y[:, -1] < 0.5 * CAPACITY_AH
    results["out_of_range_split"] = {
        name: {"n": int(mask.sum()), "median_electrolyte_mol_m3": float(np.median(far_x[mask, 3])),
               "neural_ensemble": score(far_y[mask], mean[mask])}
        for name, mask in [("delivers_over_half_capacity", ~collapsed), ("collapses_early", collapsed)] if mask.any()}
    begin = time.perf_counter()
    for row in test_x[:200]:
        model.predict(row[None])
    per_prediction = (time.perf_counter() - begin) / 200
    results["seconds_per_simulation"] = per_simulation
    results["seconds_per_ensemble_prediction"] = per_prediction
    with open("results/surrogate.json", "w") as f:
        json.dump(results, f, indent=1)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
