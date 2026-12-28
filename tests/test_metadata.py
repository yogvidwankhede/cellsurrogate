import tomllib
import unittest


def read(path):
    with open(path) as f:
        return f.read()


class Metadata(unittest.TestCase):
    """pyproject.toml, CITATION.cff and LICENSE must tell the same story."""

    def test_licence_version_and_author_agree(self):
        project = tomllib.loads(read("pyproject.toml"))["project"]
        citation = read("CITATION.cff")
        self.assertIn(f"license: {project['license']}\n", citation)
        self.assertIn(f"version: {project['version']}\n", citation)
        self.assertEqual(project["authors"], [{"name": "Yogvid Wankhede"}])
        licence = read("LICENSE")
        self.assertIn("Apache License", licence)
        self.assertIn("Copyright 2026 Yogvid Wankhede", licence)


if __name__ == "__main__":
    unittest.main()
