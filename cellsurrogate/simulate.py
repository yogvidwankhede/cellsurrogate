"""Constant-current discharges of a lithium-ion cell (PyBaMM, Chen2020 parameters)."""
import os

os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")

import numpy as np  # noqa: E402
import pybamm  # noqa: E402

POINTS = 50
CAPACITY_AH = 5.0
NAMES = ["c_rate", "neg_diffusivity_scale", "pos_diffusivity_scale", "electrolyte_mol_m3"]
LOW = np.array([0.2, 0.3, 0.3, 500.0])
HIGH = np.array([1.5, 3.0, 3.0, 1500.0])
# Faster discharges than any in training, and the union of both ranges.
FAR_LOW = np.array([1.5, 0.3, 0.3, 500.0])
FAR_HIGH = np.array([2.5, 3.0, 3.0, 1500.0])
# A cell has "collapsed" if it delivers less than half its nominal capacity.
COLLAPSE_AH = 0.5 * CAPACITY_AH


class Simulator:
    """SPMe by default; pass model="DFN" for the higher-fidelity Doyle-Fuller-Newman model."""

    def __init__(self, model="SPMe", num_threads=1, refine=1, tolerance=None, cutoff=None,
                 solver="idaklu", particle_refine=1):
        """refine > 1 multiplies the mesh points through the cell, particle_refine those in the
        particles. tolerance sets both solver tolerances (1e-8 when the mesh is refined), cutoff the
        lower voltage limit in volts, and solver is "idaklu" or "scipy" (SciPy BDF, SPMe only)."""
        params = pybamm.ParameterValues("Chen2020")
        if cutoff is not None:
            params["Lower voltage cut-off [V]"] = cutoff
        neg = params["Negative particle diffusivity [m2.s-1]"]
        pos = params["Positive particle diffusivity [m2.s-1]"]
        params.update({
            "Current function [A]": pybamm.InputParameter("current"),
            "Negative particle diffusivity [m2.s-1]": neg * pybamm.InputParameter("neg_scale"),
            "Positive particle diffusivity [m2.s-1]": pos * pybamm.InputParameter("pos_scale"),
            "Initial concentration in electrolyte [mol.m-3]": pybamm.InputParameter("electrolyte"),
        })
        chemistry = getattr(pybamm.lithium_ion, model)()
        mesh = {k: v * (refine if k.startswith("x_") else particle_refine)
                for k, v in chemistry.default_var_pts.items() if k.startswith(("x_", "r_"))}
        if tolerance is None and refine > 1:
            tolerance = 1e-8
        tolerances = {} if tolerance is None else {"rtol": tolerance, "atol": tolerance}
        if solver == "scipy":  # independent of SUNDIALS; SPMe has no algebraic equations
            engine = pybamm.ScipySolver(method="BDF", **tolerances)
        else:
            engine = pybamm.IDAKLUSolver(options={"num_threads": num_threads}, **tolerances)
        self.sim = pybamm.Simulation(
            chemistry, parameter_values=params, var_pts={**chemistry.default_var_pts, **mesh},
            solver=engine)

    @staticmethod
    def inputs(x):
        c_rate, neg, pos, electrolyte = map(float, x)
        return {"current": c_rate * CAPACITY_AH, "neg_scale": neg, "pos_scale": pos,
                "electrolyte": electrolyte}

    def lowest_electrolyte(self, x):
        """Capacity in Ah, and the lowest electrolyte concentration reached over the initial one."""
        solution = self.sim.solve([0, 1.3 * 3600 / float(x[0])], inputs=self.inputs(x))
        capacity = float(x[0]) * CAPACITY_AH * float(solution.t[-1]) / 3600
        concentration = solution["Electrolyte concentration [mol.m-3]"].entries
        return capacity, float(np.min(concentration)) / float(x[3])

    def run(self, x):
        """Return voltage at POINTS equal fractions of the discharge, and delivered capacity in Ah."""
        horizon = 1.3 * 3600 / float(x[0])
        solution = self.sim.solve([0, horizon], inputs=self.inputs(x))
        end = float(solution.t[-1])
        t = np.linspace(0, end, POINTS)
        return (np.asarray(solution["Voltage [V]"](t), dtype=float),
                float(x[0]) * CAPACITY_AH * end / 3600)


def sample(n, seed, low=LOW, high=HIGH):
    return np.random.default_rng(seed).uniform(low, high, size=(n, len(low)))


def dataset(sim, x):
    """Simulate each row. Returns (rows that solved, [voltages..., capacity], number that failed)."""
    rows, kept, failed = [], [], 0
    for row in x:
        try:
            voltage, capacity = sim.run(row)
        except pybamm.SolverError:
            failed += 1
            continue
        rows.append(np.append(voltage, capacity))
        kept.append(row)
    return np.array(kept), np.array(rows), failed
