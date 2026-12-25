import unittest

import numpy as np

from cellsurrogate.models import DeepONet, Ensemble, KernelRidge, nearest_neighbour, quadratic_ridge


def toy(n, seed):
    x = np.random.default_rng(seed).uniform(-1, 1, (n, 2))
    s = np.linspace(0, 1, 6)
    curve = x[:, :1] + x[:, 1:] * s
    return x, np.column_stack([curve, x.sum(1)])


class Baselines(unittest.TestCase):
    def test_ridge_recovers_a_quadratic(self):
        x = np.random.default_rng(0).uniform(-1, 1, (200, 2))
        y = (1 + x[:, 0] ** 2 - x[:, 0] * x[:, 1])[:, None]
        np.testing.assert_allclose(quadratic_ridge(x, y, x[:5]), y[:5], atol=1e-4)

    def test_nearest_neighbour_returns_training_row(self):
        x, y = np.array([[0.0], [1.0]]), np.array([[5.0], [7.0]])
        self.assertEqual(nearest_neighbour(x, y, np.array([[0.9]]))[0, 0], 7.0)

    def test_kernel_ridge_fits_a_smooth_function(self):
        (x, y), (tx, ty) = toy(300, 0), toy(100, 1)
        self.assertLess(np.abs(KernelRidge().fit(x, y).predict(tx) - ty).max(), 0.02)


class Networks(unittest.TestCase):
    def test_ensembles_learn_and_members_differ(self):
        (x, y), (tx, ty) = toy(512, 0), toy(100, 1)
        for net in (None, DeepONet):
            kwargs = {"net": net} if net else {}
            model = Ensemble(members=3, epochs=60, width=32, **kwargs).fit(x, y)
            mean, spread = model.predict(tx)
            self.assertEqual(mean.shape, ty.shape)
            self.assertLess(np.abs(mean - ty).mean(), 0.05)
            self.assertGreater(spread.mean(), 0)

    def test_same_seed_gives_same_model(self):
        x, y = toy(256, 0)
        a, b = (Ensemble(members=2, epochs=3, width=16, seed=4).fit(x, y).predict(x)[0] for _ in range(2))
        np.testing.assert_allclose(a, b)


if __name__ == "__main__":
    unittest.main()
