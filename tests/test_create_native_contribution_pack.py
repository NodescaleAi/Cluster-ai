import csv
import tempfile
import unittest
from pathlib import Path

from create_native_contribution_pack import FIELDS, build_rows, write_pack


class NativeContributionPackTests(unittest.TestCase):
    def test_builds_language_script_topic_matrix(self):
        rows = build_rows()
        self.assertEqual(len(rows), 18)
        self.assertEqual({r["language"] for r in rows}, {"en", "hi", "hinglish"})
        self.assertTrue(all(r["review_status"] == "pending_human_review" for r in rows))
        self.assertTrue(all(not r["question"] and not r["answer"] for r in rows))
        hindi = [r for r in rows if r["language"] == "hi"]
        self.assertTrue(all(r["writing_script"] == "Devanagari" for r in hindi))
        self.assertEqual(len({r["slot_id"] for r in rows}), len(rows))

    def test_writes_spreadsheet_compatible_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "pack.csv"
            self.assertEqual(write_pack(output), 18)
            with output.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 18)
            self.assertEqual(tuple(rows[0].keys()), FIELDS)
            self.assertTrue(all(r["review_status"] == "pending_human_review" for r in rows))


if __name__ == "__main__":
    unittest.main()
