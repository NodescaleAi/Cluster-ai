import tempfile
import unittest
from pathlib import Path

from prepare_multilingual_data import evenly_sample, prepare


class PrepareMultilingualDataTests(unittest.TestCase):
    def test_evenly_sample_spans_source(self):
        self.assertEqual(evenly_sample(["a", "b", "c", "d", "e"], 3), ["a", "c", "e"])

    def test_balancing_selects_equal_paragraph_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ben.txt").write_text("\n\n".join(f"বাংলা {i}" for i in range(2)), encoding="utf-8")
            (root / "urd.txt").write_text("\n\n".join(f"اردو {i}" for i in range(6)), encoding="utf-8")
            corpus, report = prepare(root, min_bytes_per_language=1, balance_languages=True)
            self.assertEqual(report["languages"]["ben"]["selected_paragraphs"], 2)
            self.assertEqual(report["languages"]["urd"]["selected_paragraphs"], 2)
            self.assertEqual(report["output_paragraphs"], 4)
            self.assertTrue(report["balanced_by_paragraph_count"])
            self.assertIn("### Language: ben", corpus)
            self.assertIn("### Language: urd", corpus)

    def test_unbalanced_mode_preserves_all_paragraphs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.txt").write_text("one\n\ntwo", encoding="utf-8")
            (root / "b.txt").write_text("three", encoding="utf-8")
            _, report = prepare(root)
            self.assertEqual(report["languages"]["a"]["selected_paragraphs"], 2)
            self.assertEqual(report["languages"]["b"]["selected_paragraphs"], 1)


if __name__ == "__main__":
    unittest.main()
