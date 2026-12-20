import json
import tempfile
import unittest
from pathlib import Path

from diff_native_datasets import compare


def record(example_id, prompt, answer):
    return {"metadata": {"example_id": example_id, "dataset_id": "cluster-native-v1",
                         "source": "Original seed conversation authored specifically for the Cluster AI project",
                         "license": "Pending owner review", "permission_basis": "created_by_contributor",
                         "review_status": "pending_human_review"},
            "messages": [{"role": "user", "content": prompt},
                         {"role": "assistant", "content": answer}]}


class NativeDatasetDiffTests(unittest.TestCase):
    def test_reports_added_removed_changed_and_unchanged_without_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            before, after = root / "before.jsonl", root / "after.jsonl"
            before.write_text("".join(json.dumps(x) + "\n" for x in [
                record("same", "Q1", "A1"), record("changed", "Q2", "A2"), record("removed", "Q3", "A3")]))
            after.write_text("".join(json.dumps(x) + "\n" for x in [
                record("same", "Q1", "A1"), record("changed", "Q2", "A2 revised"), record("added", "Q4", "A4")]))
            report = compare(before, after)
            self.assertEqual(report["added_ids"], ["added"])
            self.assertEqual(report["removed_ids"], ["removed"])
            self.assertEqual(report["changed_ids"], ["changed"])
            self.assertEqual(report["unchanged_records"], 1)
            self.assertNotIn("A2 revised", json.dumps(report))

    def test_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "data.jsonl"
            row = record("dup", "Q", "A")
            path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate example_id"):
                compare(path, path)


if __name__ == "__main__":
    unittest.main()
