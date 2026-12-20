import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import generate


class GenerateCliTests(unittest.TestCase):
    def test_rejects_invalid_checkpoint_before_model_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.pt"
            path.write_bytes(b"not a checkpoint")
            with patch("sys.argv", ["generate.py", "--checkpoint", str(path)]):
                with self.assertRaises(SystemExit) as raised:
                    generate.main()
            self.assertEqual(raised.exception.code, 2)

    def test_rejects_infinite_temperature(self):
        with patch("sys.argv", ["generate.py", "--temperature", "inf"]):
            with self.assertRaises(SystemExit) as raised:
                generate.main()
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
