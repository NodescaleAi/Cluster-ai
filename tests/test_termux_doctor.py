import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from termux_doctor import build_report


class TermuxDoctorTests(unittest.TestCase):
    def test_reports_missing_checkpoint_and_missing_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lines, ready = build_report(root, root / "missing.pt")
        self.assertFalse(ready)
        report = "\n".join(lines)
        self.assertIn("MISSING app file", report)
        self.assertIn("MISSING checkpoint", report)

    def test_reports_ready_when_runtime_and_torch_are_present(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "chat.py").write_text("# test", encoding="utf-8")
            (root / "cluster_ai").mkdir()
            (root / "cluster_ai" / "model.py").write_text("# test", encoding="utf-8")
            (root / "cluster_ai" / "tokenizer.py").write_text("# test", encoding="utf-8")
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"test")
            with patch("termux_doctor.check_torch", return_value=(True, "PyTorch test")):
                lines, ready = build_report(root, checkpoint)
        self.assertTrue(ready)
        self.assertIn("Status: READY", "\n".join(lines))


if __name__ == "__main__":
    unittest.main()
