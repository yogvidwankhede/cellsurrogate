import json
import os
import unittest

import numpy as np

from cellsurrogate import report


class CommittedResults(unittest.TestCase):
    def test_document_tables_match_results(self):
        report.main(check=True)

    def test_every_linked_figure_exists(self):
        for path in report.DOCUMENTS:
            with open(path) as f:
                for piece in f.read().split("](figures/")[1:]:
                    self.assertTrue(os.path.exists("figures/" + piece.split(")")[0]), piece[:40])

    def test_surrogate_is_closer_to_dfn_than_spme_on_spme_collapses(self):
        z = np.load("results/raw/dfn.npz")
        spme, dfn, pred = z["far/spme"], z["far/dfn"], z["far/surrogate"]
        collapsed = spme[:, -1] < 2.5

        def error(curve):
            return np.mean((curve[collapsed, :-1] - dfn[collapsed, :-1]) ** 2, axis=1)

        self.assertTrue(np.all(error(pred) < error(spme)))

    def test_disagreement_with_dfn_holds_under_every_setting(self):
        variants = report.load("robustness")["variants"]
        default = variants["default"]
        for name, v in variants.items():
            if "paired" in v:
                self.assertGreater(v["paired"]["spme_collapsed"], 4 * v["paired"]["dfn_collapsed"], name)
            if name.startswith(("tight", "scipy", "mesh")):
                for model in ("spme", "dfn"):
                    if model in v:
                        change = abs(v[model]["collapsed"] - default[model]["collapsed"])
                        self.assertLessEqual(change, 1, (name, model))
            for model in ("spme", "dfn"):
                if model in v:
                    self.assertLessEqual(set(v[model]["ended_by"]),
                                         {"event: Minimum voltage [V]", "solver failed"})

    def test_no_local_paths_in_results(self):
        for folder, _, names in os.walk("results"):
            for name in names:
                path = os.path.join(folder, name)
                with open(path, "rb") as f:
                    content = f.read()
                self.assertNotIn(b"/Users/", content, path)
                if name.endswith(".json"):
                    json.loads(content)


if __name__ == "__main__":
    unittest.main()
