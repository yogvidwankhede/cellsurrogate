"""Accuracy, failure detection and conformal bands, inside and outside the training range.

Writes surrogate.json and raw/cells.npz (per-cell values) to the config's output folder.

To add a surrogate, register a builder in MODELS; to add a warning signal, add it in
detector_scores. Both then appear in the results tables.
"""
import os
import time

import numpy as np

from . import config as configuration
from . import conformal, detect
from .models import DeepONet, Ensemble, KernelRidge, nearest_neighbour, quadratic_ridge
from .physics import Depletion
from .simulate import (
    CAPACITY_AH,
    COLLAPSE_AH,
    FAR_HIGH,
    FAR_LOW,
    HIGH,
    LOW,
    POINTS,
    Simulator,
    dataset,
    sample,
)


def make_data(sim, config):
    data, failed = {}, 0
    for name, n in config["sizes"].items():
        low, high = (FAR_LOW, FAR_HIGH) if name in ("far", "pool") else (LOW, HIGH)
        x, y, f = dataset(sim, sample(n, config["data_seeds"][name], low, high))
        data[name], failed = (x, y), failed + f
    return data, failed


def physics_features(physics):
    """Raw inputs plus the two depletion quantities a physicist would compute first."""
    return lambda x: np.column_stack([x, x[:, 0] / x[:, 3], physics.margin(x)])


def curve_rmse_mv(truth, pred):
    return np.sqrt(np.mean((truth[:, :POINTS] - pred[:, :POINTS]) ** 2, axis=1)) * 1000


def score(truth, pred):
    error = curve_rmse_mv(truth, pred)
    capacity = np.abs(pred[:, -1] - truth[:, -1])
    return {"n": len(truth),
            "voltage_rmse_mv_median": float(np.median(error)),
            "voltage_rmse_mv_p95": float(np.percentile(error, 95)),
            "capacity_mae_ah": float(capacity.mean()),
            "capacity_median_percent": float(np.median(capacity / truth[:, -1]) * 100)}


def evaluate(predict, data):
    out = {}
    for name in ("test", "far"):
        x, y = data[name]
        pred = predict(x)
        out[name] = score(y, pred)
        if name == "far":
            collapsed = y[:, -1] < COLLAPSE_AH
            out["far_collapsed"] = score(y[collapsed], pred[collapsed])
            out["far_not_collapsed"] = score(y[~collapsed], pred[~collapsed])
    return out


def _ensemble(x, y, seed, settings, **kwargs):
    model = Ensemble(seed=seed, **settings, **kwargs).fit(x, y)
    return lambda a: model.predict(a)[0], model


def _kernel_ridge(x, y):
    model = KernelRidge().fit(x, y)
    return model.predict, model


# name -> (uses a random seed, builder). A builder takes (x, y, seed, ensemble settings, physics)
# and returns (predict function, model object).
MODELS = {
    "nearest_neighbour": (False, lambda x, y, *_: (lambda a: nearest_neighbour(x, y, a), None)),
    "quadratic_ridge": (False, lambda x, y, *_: (lambda a: quadratic_ridge(x, y, a), None)),
    "kernel_ridge": (False, lambda x, y, *_: _kernel_ridge(x, y)),
    "mlp_ensemble": (True, lambda x, y, seed, settings, _: _ensemble(x, y, seed, settings)),
    "mlp_ensemble_physics": (True, lambda x, y, seed, settings, physics: _ensemble(
        x, y, seed, settings, features=physics_features(physics))),
    "deeponet_ensemble": (True, lambda x, y, seed, settings, _: _ensemble(
        x, y, seed, settings, net=DeepONet)),
}


def accuracy(data, physics, config, raw, log):
    """Score every configured model. Seeded models report the median over model seeds."""
    (x, y), out, primary = data["train"], {}, None
    for name in config["models"]:
        seeded, build = MODELS[name]
        runs, seconds = [], []
        for seed in config["model_seeds"] if seeded else [0]:
            start = time.time()
            predict, model = build(x, y, seed, config["ensemble"], physics)
            seconds.append(time.time() - start)
            runs.append(evaluate(predict, data))
            for part in ("test", "far"):
                pred = predict(data[part][0])
                raw[f"{part}/{name}/seed{seed}/rmse_mv"] = curve_rmse_mv(data[part][1], pred)
                raw[f"{part}/{name}/seed{seed}/capacity_ah"] = pred[:, -1]
            if name == "mlp_ensemble" and primary is None:
                primary = model
            log(f"{name} seed {seed}: {seconds[-1]:.0f}s "
                f"test {runs[-1]['test']['voltage_rmse_mv_median']:.3f} mV "
                f"far p95 {runs[-1]['far']['voltage_rmse_mv_p95']:.1f} mV")
        out[name] = {part: {k: float(np.median([r[part][k] for r in runs])) for k in runs[0][part]}
                     for part in runs[0]}
        for part in out[name]:
            values = [r[part]["voltage_rmse_mv_median"] for r in runs]
            out[name][part]["voltage_rmse_mv_median_range"] = [min(values), max(values)]
        out[name]["train_seconds"] = float(np.median(seconds))
    return out, primary


def detector_scores(model, data, physics, x):
    """Label-free scores; larger means more suspect."""
    train_x = data["train"][0]
    _, spread = model.predict(x)
    return {"c_rate": x[:, 0],
            "c_rate_over_electrolyte": x[:, 0] / x[:, 3],
            "ensemble_disagreement": spread[:, :POINTS].max(1),
            "knn_distance": detect.knn_distance(train_x, x),
            "mahalanobis": detect.mahalanobis(train_x, x),
            "depletion_margin": -physics.margin(x)}


def detection(model, data, physics, config, raw):
    bad_mv = config["bad_curve_mv"]
    far_x, far_y = data["far"]
    error = curve_rmse_mv(far_y, model.predict(far_x)[0])
    targets = {"collapse": far_y[:, -1] < COLLAPSE_AH, "bad_curve": error > bad_mv}
    scores = detector_scores(model, data, physics, far_x)
    for part in ("test", "far"):
        raw[f"{part}/inputs"] = data[part][0]
        raw[f"{part}/capacity_ah"] = data[part][1][:, -1]
    raw.update({f"far/score/{name}": value for name, value in scores.items()})
    out = {"bad_curve_threshold_mv": bad_mv,
           "training_collapses": int((data["train"][1][:, -1] < COLLAPSE_AH).sum()),
           "positives": {k: int(v.sum()) for k, v in targets.items()},
           "auroc": {name: {k: detect.auroc(s, v) for k, v in targets.items()}
                     for name, s in scores.items()}}

    pool_x, pool_y = data["pool"]
    pool_collapse = pool_y[:, -1] < COLLAPSE_AH
    out["supervised_classifier"] = {}
    for m in [m for m in (25, 100, 400) if m < len(pool_x)] + [len(pool_x)]:
        picks = [np.random.default_rng(s).choice(len(pool_x), m, replace=False) for s in range(20)]
        values = [detect.logistic(pool_x[i], pool_collapse[i], far_x) for i in picks]
        aucs = [detect.auroc(v, targets["collapse"]) for v in values if v is not None]
        if not aucs:
            continue
        out["supervised_classifier"][str(m)] = {
            "auroc_median": float(np.median(aucs)), "auroc_min": float(min(aucs)), "draws": len(aucs)}

    # Abstention rules fixed before seeing any far cell: thresholds come from in-range calibration
    # cells (99th percentile) or from physics (margin <= 0).
    cal = detector_scores(model, data, physics, data["calibration"][0])
    test_x, test_y = data["test"]
    test = detector_scores(model, data, physics, test_x)
    thresholds = {name: float(np.quantile(cal[name], 0.99))
                  for name in ("c_rate", "ensemble_disagreement", "knn_distance", "mahalanobis")}
    thresholds["depletion_margin"] = -1e-9
    out["abstention"] = {}
    for name, threshold in thresholds.items():
        flag = scores[name] > threshold
        accepted = error[~flag]
        out["abstention"][name] = {
            "threshold": threshold,
            "in_range_abstain_fraction": float((test[name] > threshold).mean()),
            "far_abstain_fraction": float(flag.mean()),
            "collapse": detect.rates(flag, targets["collapse"]),
            "bad_curve": detect.rates(flag, targets["bad_curve"]),
            "accepted_cells": int((~flag).sum()),
            "accepted_rmse_mv_median": float(np.median(accepted)) if len(accepted) else None,
            "accepted_rmse_mv_p95": float(np.percentile(accepted, 95)) if len(accepted) else None,
            "accepted_bad_fraction": float((accepted > bad_mv).mean()) if len(accepted) else None}

    # Risk-coverage: accept the least suspect fraction and see how many accepted curves are bad.
    fractions = np.linspace(0.05, 1.0, 20)
    out["risk_coverage"] = {"accepted_fraction": fractions.tolist(), "bad_fraction": {
        name: [float(targets["bad_curve"][np.argsort(s, kind="stable")[:int(f * len(s))]].mean())
               for f in fractions] for name, s in scores.items()}}
    collapse_margin = physics.margin(far_x)
    out["scatter"] = {"margin": np.round(collapse_margin, 5).tolist(),
                      "capacity_ah": np.round(far_y[:, -1], 4).tolist(),
                      "rmse_mv": np.round(error, 3).tolist()}
    return out


def tilted(x, rng, n):
    """Resample toward fast, electrolyte-starved cells, staying inside the training range."""
    unit = (x - LOW) / (HIGH - LOW)
    ratio = np.exp(3 * unit[:, 0] - 3 * unit[:, 3])
    return rng.choice(len(x), n, p=ratio / ratio.sum()), ratio


def bands(model, data, physics, config):
    settings = config["conformal"]
    nominal = settings["coverage"]
    cal_x, cal_y = data["calibration"]
    parts = {}
    for name in ("calibration", "test", "far", "pool"):
        x, y = data[name]
        mean, spread = model.predict(x)
        parts[name] = (y[:, :POINTS], mean[:, :POINTS], spread[:, :POINTS])
    cal_scores = conformal.scores(*parts["calibration"])
    factor = conformal.quantile(cal_scores, nominal)

    def summary(part, keep, q):
        truth, mean, spread = (a[keep] for a in part)
        return {"n": len(truth), "coverage": conformal.covered(truth, mean, spread, q),
                "half_width_mv_median": float(np.median(q * spread) * 1000)}

    every = slice(None)
    far_x = data["far"][0]
    safe = physics.margin(far_x) > 0
    out = {"nominal": nominal,
           "split": {"in_range": summary(parts["test"], every, factor),
                     "far": summary(parts["far"], every, factor),
                     "far_after_abstention": summary(parts["far"], safe, factor)}}

    # Covariate shift inside the training support, where likelihood-ratio weighting is defined.
    rng = np.random.default_rng(7)
    shifted_x = sample(20000, 8)
    picked, _ = tilted(shifted_x, rng, settings["tilted_cells"])
    shifted_x, shifted_y, _ = dataset(Simulator(), shifted_x[picked])
    mean, spread = model.predict(shifted_x)
    truth, mean, spread = shifted_y[:, :POINTS], mean[:, :POINTS], spread[:, :POINTS]
    _, cal_ratio = tilted(cal_x, rng, 1)
    _, shifted_ratio = tilted(shifted_x, rng, 1)
    q = conformal.weighted_quantile(cal_scores, cal_ratio, shifted_ratio, nominal)
    out["shift_inside_support"] = {
        "split": {"coverage": conformal.covered(truth, mean, spread, factor),
                  "half_width_mv_median": float(np.median(factor * spread) * 1000)},
        "weighted": {"coverage": float(np.mean(conformal.scores(truth, mean, spread) <= q)),
                     "half_width_mv_median": float(np.median(q[:, None] * spread) * 1000),
                     "infinite_fraction": float(np.mean(~np.isfinite(q)))}}

    # Faster rates than any calibration cell: the likelihood ratio is infinite for every one.
    q = conformal.weighted_quantile(
        cal_scores, np.ones(len(cal_scores)), np.full(len(far_x), np.inf), nominal)
    out["weighted_on_far_infinite_fraction"] = float(np.mean(~np.isfinite(q)))

    # A few simulated cells from the new regime, used only to recalibrate.
    pool_x = data["pool"][0]
    pool_scores = conformal.scores(*parts["pool"])
    pool_safe = physics.margin(pool_x) > 0
    truth, mean, spread = parts["far"]
    far_scores = conformal.scores(truth, mean, spread)
    collapsed = data["far"][1][:, -1] < COLLAPSE_AH
    out["recalibration"] = {}
    for m in settings["recalibration_labels"]:
        rows = {"pooled": [], "by_physics_group": []}
        for draw in range(settings["draws"]):
            pick = np.random.default_rng(draw).choice(len(pool_x), m, replace=False)
            pooled = np.full(len(far_x), conformal.quantile(pool_scores[pick], nominal))
            grouped = np.empty(len(far_x))
            for group in (True, False):
                grouped[safe == group] = conformal.quantile(
                    pool_scores[pick][pool_safe[pick] == group], nominal)
            for name, q in (("pooled", pooled), ("by_physics_group", grouped)):
                hit = far_scores <= q
                width = np.median(q[:, None] * spread, axis=1) * 1000
                rows[name].append([hit.mean(), hit[collapsed].mean(), hit[~collapsed].mean(),
                                   np.median(width[safe]), np.median(width[~safe]),
                                   np.mean(~np.isfinite(q))])
        keys = ("coverage", "coverage_collapsed", "coverage_not_collapsed",
                "half_width_mv_physics_safe", "half_width_mv_physics_depleted", "infinite_fraction")
        out["recalibration"][str(m)] = {}
        for name, values in rows.items():
            values = np.array(values)
            stats = {k: float(np.median(values[:, i]) if "width" in k else values[:, i].mean())
                     for i, k in enumerate(keys)}
            stats = {k: (v if np.isfinite(v) else None) for k, v in stats.items()}
            out["recalibration"][str(m)][name] = stats
    return out


def main():
    config = configuration.from_command_line(__doc__.splitlines()[0])
    physics, raw, start = Depletion(), {}, time.time()
    data, failed = make_data(Simulator(), config)
    log = lambda message: print(f"[{time.time() - start:6.0f}s] {message}", flush=True)  # noqa: E731
    log(f"simulated; {failed} failed")
    results = {"simulations": {**{k: len(v[0]) for k, v in data.items()}, "failed": failed},
               "nominal_capacity_ah": CAPACITY_AH}
    results["accuracy"], model = accuracy(data, physics, config, raw, log)
    results["detection"] = detection(model, data, physics, config, raw)
    log("detection done")
    results["conformal"] = bands(model, data, physics, config)
    log("conformal done")
    np.savez_compressed(os.path.join(config["output"], "raw", "cells.npz"),
                        **{k: np.asarray(v, np.float32) for k, v in raw.items()})
    configuration.write(config, "surrogate", results)


if __name__ == "__main__":
    main()
