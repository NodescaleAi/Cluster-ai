import tempfile
import unittest
from pathlib import Path

from generate_sbom import inventory


class DependencyInventoryTests(unittest.TestCase):
    def test_lists_direct_declared_dependency_and_scope_limits(self):
        with tempfile.TemporaryDirectory() as directory:
            req = Path(directory) / "requirements.txt"
            req.write_text("torch>=2.2,<3\n", encoding="utf-8")
            report = inventory(req)
        self.assertEqual(report["dependencies"][0]["name"], "torch")
        self.assertEqual(report["dependencies"][0]["declared_constraint"], ">=2.2,<3")
        self.assertTrue(report["dependencies"][0]["direct"])
        self.assertTrue(any("not a complete transitive SBOM" in note for note in report["limitations"]))


if __name__ == "__main__":
    unittest.main()
