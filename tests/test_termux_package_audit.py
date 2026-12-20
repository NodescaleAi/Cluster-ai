import subprocess
import sys
import unittest
from pathlib import Path


class TermuxPackageAuditTests(unittest.TestCase):
    def test_recipe_has_pinned_source_and_declares_torch(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "audit_termux_package.py"
        result = subprocess.run(
            [sys.executable, str(script)],
            check=False, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Termux package audit: static checks passed.", result.stdout)
        self.assertIn("does not prove a .deb can be built", result.stdout)


if __name__ == "__main__":
    unittest.main()
