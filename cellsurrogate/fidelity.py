"""Re-run test cells with the Doyle-Fuller-Newman model: does what SPMe shows survive?

Writes dfn.json and raw/dfn.npz to the config's output folder.
"""
import json
import os

import numpy as np

from . import config as configuration
from . import detect
from .experiment import curve_rmse_mv
from .models import Ensemble
from .physics import Depletion
from .simulate import COLLAPSE_AH, FAR_HIGH, FAR_LOW, HIGH, LOW, Simulator, dataset, sample


def solve_both(x, spme, dfn):
    rows, a, b = [], [], []
    for row in x:
        try:
            (va, qa), (vb, qb) = spme.run(row), dfn.run(row)
        except Exception as error:  # DFN can fail to start on starved cells; count, do not hide
            print(f"skipped {np.round(row, 3).tolist()}: {type(error).__name__}", flush=True)
            continue
        rows.append(row)
        a.append(np.append(va, qa))
        b.append(np.append(vb, qb))
    return np.array(rows), np.array(a), np.array(b)


def mesh_check(x, spme_capacity, dfn_capacity, cells=10):
    """Do cells that only SPMe collapses stay that way on a finer mesh and tighter tolerances?"""
    only = np.flatnonzero((spme_capacity < COLLAPSE_AH) & (dfn_capacity >= COLLAPSE_AH))
    if not len(only):
        return []
    picks = only[np.argsort(spme_capacity[only])][np.linspace(0, len(only) - 1, cells).astype(int)]
    models = {(name, refine): Simulator(name, refine=refine) for name in ("SPMe", "DFN")
              for refine in (1, 3)}
    rows = []
    for i in dict.fromkeys(picks.tolist()):
        row = {"inputs": x[i].tolist()}
        for (name, refine), sim in models.items():
            capacity, lowest = sim.lowest_electrolyte(x[i])
            key = f"{name.lower()}_{'fine' if refine > 1 else 'default'}"
            row[key] = {"capacity_ah": capacity, "lowest_electrolyte_ratio": lowest}
        rows.append(row)
    return rows


def summary(values):
    return {"median": float(np.median(values)), "p95": float(np.percentile(values, 95))}


def main():
    config = configuration.from_command_line(__doc__.splitlines()[0])
    cells, seeds, raw = config["fidelity_cells"], config["data_seeds"], {}
    spme, dfn, physics = Simulator(), Simulator("DFN"), Depletion()
    train_x, train_y, _ = dataset(spme, sample(config["sizes"]["train"], seeds["train"]))
    model = Ensemble(**config["ensemble"]).fit(train_x, train_y)
    results = {"cells_requested": cells}
    for name, seed, low, high in ((
            "in_range", seeds["test"], LOW, HIGH), ("far", seeds["far"], FAR_LOW, FAR_HIGH)):
        x, a, b = solve_both(sample(cells, seed, low, high), spme, dfn)
        pred = model.predict(x)[0]
        raw.update({f"{name}/inputs": x, f"{name}/spme": a, f"{name}/dfn": b,
                    f"{name}/surrogate": pred})
        spme_collapse, dfn_collapse = a[:, -1] < COLLAPSE_AH, b[:, -1] < COLLAPSE_AH
        margin = physics.margin(x)
        part = {"n": len(x), "failed": cells - len(x),
                "spme_vs_dfn_rmse_mv": summary(curve_rmse_mv(b, a)),
                "surrogate_vs_spme_rmse_mv": summary(curve_rmse_mv(a, pred)),
                "surrogate_vs_dfn_rmse_mv": summary(curve_rmse_mv(b, pred)),
                "spme_vs_dfn_capacity_ah": summary(np.abs(a[:, -1] - b[:, -1])),
                "collapse": {"spme": int(spme_collapse.sum()), "dfn": int(dfn_collapse.sum()),
                             "both": int((spme_collapse & dfn_collapse).sum())}}
        if dfn_collapse.any():
            part["margin_detector_on_dfn"] = {"auroc": detect.auroc(-margin, dfn_collapse),
                                             **detect.rates(margin <= 0, dfn_collapse)}
            keep = margin > 0
            part["accepted_surrogate_vs_dfn_rmse_mv"] = summary(curve_rmse_mv(b[keep], pred[keep]))
            part["accepted_surrogate_vs_spme_bad_fraction"] = float(
                (curve_rmse_mv(a[keep], pred[keep]) > config["bad_curve_mv"]).mean())
        if name == "far":
            results["mesh_check"] = mesh_check(x, a[:, -1], b[:, -1])
        results[name] = part
        print(name, json.dumps(part), flush=True)
    np.savez_compressed(os.path.join(config["output"], "raw", "dfn.npz"),
                        **{k: np.asarray(v, np.float32) for k, v in raw.items()})
    configuration.write(config, "dfn", results)


if __name__ == "__main__":
    main()
