import unittest

import numpy as np
import pybamm

from cellsurrogate import config, robustness


class Robustness(unittest.TestCase):
    def test_compare_counts_cells_that_change_side_and_skips_failures(self):
        default = np.array([1.0, 4.0, 4.0, np.nan])
        variant = np.array([3.0, 2.0, 4.0, 1.0])
        out = robustness.compare(variant, default)
        self.assertEqual((out["n"], out["failed"], out["collapsed"]), (4, 0, 1))
        self.assertEqual((out["newly_collapsed"], out["no_longer_collapsed"]), (1, 1))
        self.assertEqual(out["max_change_ah"], 2.0)

    def test_floors_are_restored(self):
        before = dict(pybamm.settings.tolerances)
        with robustness.floors({"D_e__c_e": 50}):
            self.assertEqual(pybamm.settings.tolerances["D_e__c_e"], 50)
        self.assertEqual(pybamm.settings.tolerances, before)

    def test_floor_names_in_the_configs_exist_in_pybamm(self):
        for path in (config.DEFAULT, "configs/smoke.json"):
            for options in config.load(path)["robustness"].values():
                self.assertLessEqual(set(options.get("floor", {})), set(pybamm.settings.tolerances))


if __name__ == "__main__":
    unittest.main()
