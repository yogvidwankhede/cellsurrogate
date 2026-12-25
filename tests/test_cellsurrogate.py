import unittest

import numpy as np

from cellsurrogate.models import conformal_scale, covered, nearest_neighbour, quadratic_ridge
from cellsurrogate.simulate import HIGH, LOW, Simulator, sample


class Models(unittest.TestCase):
    def test_ridge_recovers_a_quadratic(self):
        x = np.random.default_rng(0).uniform(-1, 1, (200, 2))
        y = (1 + x[:, 0] ** 2 - x[:, 0] * x[:, 1])[:, None]
        np.testing.assert_allclose(quadratic_ridge(x, y, x[:5]), y[:5], atol=1e-4)

    def test_nearest_neighbour_returns_training_row(self):
        x, y = np.array([[0.0], [1.0]]), np.array([[5.0], [7.0]])
        self.assertEqual(nearest_neighbour(x, y, np.array([[0.9]]))[0, 0], 7.0)

    def test_conformal_factor_covers_calibration_set(self):
        r = np.random.default_rng(1)
        truth, mean, spread = r.normal(size=(100, 4)), np.zeros((100, 4)), np.ones((100, 4))
        self.assertGreaterEqual(covered(truth, mean, spread, conformal_scale(truth, mean, spread)), 0.9)


class Physics(unittest.TestCase):
    def test_faster_discharge_gives_less_capacity_and_voltage(self):
        sim = Simulator()
        slow_v, slow_q = sim.run([0.5, 1, 1, 1000])
        fast_v, fast_q = sim.run([1.5, 1, 1, 1000])
        self.assertLess(fast_q, slow_q)
        self.assertLess(fast_v.mean(), slow_v.mean())

    def test_samples_stay_in_range(self):
        x = sample(100, 0)
        self.assertTrue(np.all(x >= LOW) and np.all(x <= HIGH))


if __name__ == "__main__":
    unittest.main()
