import tempfile
import unittest
from pathlib import Path

from audit_multilingual_data import audit_directory, split_paragraphs


class MultilingualAuditTests(unittest.TestCase):
    def test_split_paragraphs_normalizes_line_endings(self):
        self.assertEqual(split_paragraphs("one\r\ntwo\r\n\r\nthree"), ["one\ntwo", "three"])

    def test_reports_sizes_short_text_and_cross_language_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "en.txt").write_text("A repeated paragraph.\n\nA second paragraph with enough text.", encoding="utf-8")
            (root / "hi.txt").write_text("A repeated paragraph.\n\nयह एक पर्याप्त लंबा हिंदी अनुच्छेद है।", encoding="utf-8")
            report = audit_directory(root)
            self.assertEqual(report["language_count"], 2)
            self.assertEqual(report["total_paragraphs"], 4)
            self.assertEqual(report["duplicate_paragraphs"], 1)
            self.assertGreater(report["total_utf8_bytes"], 0)
            self.assertTrue(report["warnings"])

    def test_empty_language_file_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "en.txt").write_text("valid paragraph with enough text", encoding="utf-8")
            (root / "ur.txt").write_text("", encoding="utf-8")
            report = audit_directory(root)
            self.assertTrue(any("ur.txt" in warning for warning in report["warnings"]))


if __name__ == "__main__":
    unittest.main()
