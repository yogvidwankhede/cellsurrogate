import unittest

import numpy as np

from cellsurrogate.intervals import bootstrap, wilson


class Intervals(unittest.TestCase):
    def test_wilson_stays_inside_zero_and_one(self):
        everything = wilson(50, 50)
        self.assertAlmostEqual(everything["high"], 1.0)
        self.assertLess(everything["low"], 1.0)
        self.assertEqual(wilson(0, 50)["low"], 0.0)

    def test_bootstrap_brackets_the_statistic_and_repeats(self):
        x = np.random.default_rng(1).normal(size=400)
        first = bootstrap(lambda rows: np.median(x[rows]), len(x))
        self.assertTrue(first["low"] <= first["value"] <= first["high"])
        self.assertEqual(first, bootstrap(lambda rows: np.median(x[rows]), len(x)))


if __name__ == "__main__":
    unittest.main()
