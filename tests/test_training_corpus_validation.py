import tempfile
import unittest
from pathlib import Path

from validate_training_corpus import validate


class TrainingCorpusValidationTests(unittest.TestCase):
    def test_accepts_all_requested_languages_with_enough_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ben.txt").write_text(("বাংলা লেখা। " * 150), encoding="utf-8")
            (root / "urd.txt").write_text(("اردو متن۔ " * 150), encoding="utf-8")
            report = validate(root, ["ben", "urd"], 1000)
            self.assertTrue(report["valid"])
            self.assertEqual(report["missing_languages"], [])

    def test_fails_when_a_requested_language_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ben.txt").write_text("বাংলা লেখা। " * 150, encoding="utf-8")
            report = validate(root, ["ben", "urd"], 1000)
            self.assertFalse(report["valid"])
            self.assertEqual(report["missing_languages"], ["urd"])

    def test_fails_when_language_file_is_too_small(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ben.txt").write_text("short", encoding="utf-8")
            report = validate(root, ["ben"], 1000)
            self.assertFalse(report["valid"])
            self.assertEqual(report["invalid_languages"], ["ben"])

    def test_empty_file_is_invalid(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ben.txt").write_text("", encoding="utf-8")
            report = validate(root, ["ben"], 1)
            self.assertFalse(report["valid"])


if __name__ == "__main__":
    unittest.main()
