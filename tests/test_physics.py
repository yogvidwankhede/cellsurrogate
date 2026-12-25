import unittest

import numpy as np

from cellsurrogate.physics import Depletion
from cellsurrogate.simulate import COLLAPSE_AH, HIGH, LOW, Simulator, sample


class Physics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim, cls.physics = Simulator(), Depletion()

    def test_faster_discharge_gives_less_capacity_and_voltage(self):
        slow_v, slow_q = self.sim.run([0.5, 1, 1, 1000])
        fast_v, fast_q = self.sim.run([1.5, 1, 1, 1000])
        self.assertLess(fast_q, slow_q)
        self.assertLess(fast_v.mean(), slow_v.mean())

    def test_samples_stay_in_range(self):
        x = sample(100, 0)
        self.assertTrue(np.all(x >= LOW) and np.all(x <= HIGH))

    def test_margin_falls_with_rate_and_rises_with_electrolyte(self):
        rates = self.physics.margin([[c, 1, 1, 1000] for c in (0.0, 0.5, 1.5, 2.5)])
        self.assertAlmostEqual(float(rates[0]), 1.0, places=2)
        self.assertTrue(np.all(np.diff(rates) < 0))
        salt = self.physics.margin([[2.0, 1, 1, c] for c in (500, 800, 1100)])
        self.assertTrue(np.all(np.diff(salt) > 0))

    def test_margin_separates_a_starved_cell_from_a_healthy_one(self):
        starved, healthy = [2.4, 1, 1, 550], [1.6, 1, 1, 1200]
        self.assertLess(self.physics.margin(starved)[0], 0)
        self.assertGreater(self.physics.margin(healthy)[0], 0)
        self.assertLess(self.sim.run(starved)[1], COLLAPSE_AH)
        self.assertGreater(self.sim.run(healthy)[1], COLLAPSE_AH)


if __name__ == "__main__":
    unittest.main()
