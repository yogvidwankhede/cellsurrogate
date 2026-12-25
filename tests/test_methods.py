import unittest

import numpy as np

from cellsurrogate import conformal, detect


class Conformal(unittest.TestCase):
    def test_split_quantile_covers_exchangeable_cells(self):
        r = np.random.default_rng(1)
        hits = []
        for _ in range(400):
            s = np.abs(r.normal(size=200))
            hits.append(np.mean(s[100:] <= conformal.quantile(s[:100])))
        self.assertAlmostEqual(float(np.mean(hits)), 0.9, delta=0.015)

    def test_too_few_cells_gives_an_infinite_band(self):
        self.assertEqual(conformal.quantile(np.arange(8.0)), float("inf"))
        self.assertEqual(conformal.quantile(np.arange(9.0)), 8.0)

    def test_equal_weights_match_split_conformal(self):
        s = np.random.default_rng(2).random(99)
        q = conformal.weighted_quantile(s, np.ones(99), np.ones(3))
        np.testing.assert_allclose(q, conformal.quantile(s))

    def test_disjoint_support_is_infinite(self):
        q = conformal.weighted_quantile(np.arange(50.0), np.ones(50), np.full(4, np.inf))
        self.assertTrue(np.all(np.isinf(q)))

    def test_weights_restore_coverage_under_a_known_shift(self):
        r = np.random.default_rng(3)
        cal = r.uniform(size=20000)
        test = np.sqrt(r.uniform(size=20000))  # density 2x, ratio to calibration 2x
        cal_s, test_s = cal * np.abs(r.normal(size=20000)), test * np.abs(r.normal(size=20000))
        q = conformal.weighted_quantile(cal_s, 2 * cal, 2 * test)
        self.assertAlmostEqual(float(np.mean(test_s <= q)), 0.9, delta=0.01)
        self.assertLess(np.mean(test_s <= conformal.quantile(cal_s)), 0.86)


class Detect(unittest.TestCase):
    def test_auroc(self):
        positive = np.array([False, False, True, True])
        self.assertEqual(detect.auroc(np.array([1.0, 2, 3, 4]), positive), 1.0)
        self.assertEqual(detect.auroc(np.array([4.0, 3, 2, 1]), positive), 0.0)
        self.assertEqual(detect.auroc(np.ones(4), positive), 0.5)

    def test_classifier_needs_both_classes(self):
        x = np.random.default_rng(0).uniform(size=(100, 2))
        self.assertIsNone(detect.logistic(x, np.zeros(100, bool), x))
        score = detect.logistic(x, x[:, 0] > 0.5, x)
        self.assertGreater(detect.auroc(score, x[:, 0] > 0.5), 0.99)


if __name__ == "__main__":
    unittest.main()
