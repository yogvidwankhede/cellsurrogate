"""Constant-current discharges of a lithium-ion cell (PyBaMM SPMe, Chen2020 parameters)."""
import numpy as np
import pybamm

POINTS = 50
CAPACITY_AH = 5.0
NAMES = ["c_rate", "neg_diffusivity_scale", "pos_diffusivity_scale", "electrolyte_mol_m3"]
LOW = np.array([0.2, 0.3, 0.3, 500.0])
HIGH = np.array([1.5, 3.0, 3.0, 1500.0])


class Simulator:
    def __init__(self):
        params = pybamm.ParameterValues("Chen2020")
        neg = params["Negative particle diffusivity [m2.s-1]"]
        pos = params["Positive particle diffusivity [m2.s-1]"]
        params.update({
            "Current function [A]": pybamm.InputParameter("current"),
            "Negative particle diffusivity [m2.s-1]": neg * pybamm.InputParameter("neg_scale"),
            "Positive particle diffusivity [m2.s-1]": pos * pybamm.InputParameter("pos_scale"),
            "Initial concentration in electrolyte [mol.m-3]": pybamm.InputParameter("electrolyte"),
        })
        self.sim = pybamm.Simulation(pybamm.lithium_ion.SPMe(), parameter_values=params,
                                     solver=pybamm.IDAKLUSolver())

    def run(self, x):
        """Return voltage at POINTS equal fractions of the discharge, and delivered capacity in Ah."""
        c_rate, neg, pos, electrolyte = map(float, x)
        current = c_rate * CAPACITY_AH
        horizon = 1.3 * 3600 / c_rate
        solution = self.sim.solve([0, horizon], inputs={"current": current, "neg_scale": neg,
                                                        "pos_scale": pos, "electrolyte": electrolyte})
        end = float(solution.t[-1])
        t = np.linspace(0, end, POINTS)
        return np.asarray(solution["Voltage [V]"](t), dtype=float), current * end / 3600


def sample(n, seed, low=LOW, high=HIGH):
    return np.random.default_rng(seed).uniform(low, high, size=(n, len(low)))
