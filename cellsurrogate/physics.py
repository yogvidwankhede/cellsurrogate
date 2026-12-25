"""Label-free estimate of electrolyte depletion from the cell's design parameters.

Quasi-steady electrolyte diffusion with the reaction spread uniformly through each electrode:

    eps(x)^b D(c) dc/dx = -J(x)

with the concentration-dependent diffusivity of the parameter set and the porosity-weighted mean
concentration held at its initial value. The substitution phi(c) = integral of D from 0 to c
makes this linear, so only the integration constant has to be found numerically. The lowest
concentration is at the positive current collector. ``margin`` is that concentration divided by
the initial one: at or below zero, the estimate says the electrolyte runs out. No fitted
parameters and no simulations.
"""
import numpy as np
import pybamm

from .simulate import CAPACITY_AH

FARADAY = 96485.33212


class Depletion:
    def __init__(self, parameter_set="Chen2020", cells=20):
        p = pybamm.ParameterValues(parameter_set)
        regions = ("Negative electrode", "Separator", "Positive electrode")
        length = [p[f"{r} thickness [m]"] for r in regions]
        porosity = [p[f"{r} porosity"] for r in regions]
        brugg = [p[f"{r} Bruggeman coefficient (electrolyte)"] for r in regions]
        area = p["Electrode height [m]"] * p["Electrode width [m]"]
        # Molar flux per unit C-rate, mol m-2 s-1.
        self.flux = (1 - p["Cation transference number"]) * CAPACITY_AH / area / FARADAY

        # drop[i]: integral of J / (J_separator * eps^b) from x=0 to the i-th point.
        drop, weight = [0.0], []
        for region, (size, eps, b) in enumerate(zip(length, porosity, brugg, strict=True)):
            h = size / cells
            for i in range(cells):
                mid = (i + 0.5) / cells
                shape = (mid, 1.0, 1.0 - mid)[region]
                drop.append(drop[-1] + shape * h / eps ** b)
                weight.append(eps * h)
        self.drop = np.array(drop)
        self.weight = np.array(weight) / sum(weight)

        grid = np.linspace(0.0, 4000.0, 4001)
        temperature = p["Ambient temperature [K]"]
        diffusivity = p["Electrolyte diffusivity [m2.s-1]"]
        d = np.array([float(diffusivity(pybamm.Scalar(c), temperature).evaluate()) for c in grid])
        phi = np.concatenate([[0.0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(grid))])
        # Extend linearly below zero so the margin stays continuous once the electrolyte runs out.
        self.c_grid = np.concatenate([[-20000.0], grid])
        self.phi_grid = np.concatenate([[-20000.0 * d[0]], phi])

    def margin(self, x):
        """Lowest electrolyte concentration over initial, one value per input row."""
        x = np.atleast_2d(x)
        c0 = x[:, 3]
        q = self.flux * x[:, 0]
        phi0 = np.interp(c0, self.c_grid, self.phi_grid)
        low, high = phi0.copy(), phi0 + q * self.drop[-1]
        for _ in range(30):
            top = 0.5 * (low + high)
            c = np.interp(top[:, None] - q[:, None] * self.drop[None, :], self.phi_grid, self.c_grid)
            mean = 0.5 * (c[:, 1:] + c[:, :-1]) @ self.weight
            low, high = np.where(mean < c0, top, low), np.where(mean < c0, high, top)
        return np.interp(0.5 * (low + high) - q * self.drop[-1], self.phi_grid, self.c_grid) / c0
