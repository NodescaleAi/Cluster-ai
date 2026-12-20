import subprocess
import sys
import unittest
from pathlib import Path


class TermuxPackageAuditTests(unittest.TestCase):
    def test_unreleased_recipe_is_blocked_until_pinned_and_checksummed(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "audit_termux_package.py"
        result = subprocess.run(
            [sys.executable, str(script)],
            check=False, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("Termux package audit: BLOCKED", result.stdout)
        self.assertIn("disables source checksum", result.stdout)
        self.assertIn("immutable release/tag", result.stdout)


if __name__ == "__main__":
    unittest.main()
