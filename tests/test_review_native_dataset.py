import csv
import json
import tempfile
import unittest
from pathlib import Path

from review_native_dataset import apply_review_sheet, export_review_sheet


def record(example_id="ex-1"):
    return {
        "metadata": {
            "dataset_id": "cluster-native-v1",
            "example_id": example_id,
            "review_status": "pending_human_review",
            "language": "en",
        },
        "messages": [
            {"role": "user", "content": "Question?"},
            {"role": "assistant", "content": "Answer."},
        ],
    }


class NativeReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / "source.jsonl"
        self.source.write_text("\n".join(json.dumps(record(x)) for x in ("ex-1", "ex-2")) + "\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_export_contains_all_records_and_blank_decisions(self):
        sheet = self.root / "review.csv"
        self.assertEqual(export_review_sheet(self.source, sheet), 2)
        with sheet.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["decision"], "")
        self.assertIn("USER: Question?", rows[0]["conversation"])

    def test_approval_requires_all_review_gates_and_complete_sheet(self):
        sheet = self.root / "review.csv"
        export_review_sheet(self.source, sheet)
        with sheet.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
            fields = rows[0].keys()
        for row in rows:
            row.update({
                "decision": "approve",
                "topic_tags_checked": "yes",
                "correctness_checked": "yes",
                "privacy_checked": "yes",
                "safety_checked": "yes",
                "language_checked": "yes",
                "rights_confirmed": "yes",
            })
        with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fields))
            writer.writeheader()
            writer.writerows(rows)
        output = self.root / "reviewed.jsonl"
        self.assertEqual(apply_review_sheet(self.source, sheet, output), 2)
        result = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertTrue(all(x["metadata"]["review_status"] == "approved" for x in result))
        self.assertTrue(all(x["metadata"]["topic_tag_status"] == "human_reviewed" for x in result))

    def test_approval_without_rights_confirmation_is_rejected(self):
        sheet = self.root / "review.csv"
        export_review_sheet(self.source, sheet)
        with sheet.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
            fields = rows[0].keys()
        for row in rows:
            row.update({"decision": "approve", "topic_tags_checked": "yes", "correctness_checked": "yes",
                        "privacy_checked": "yes", "safety_checked": "yes",
                        "language_checked": "yes", "rights_confirmed": "no"})
        with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fields))
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "rights_confirmed"):
            apply_review_sheet(self.source, sheet, self.root / "out.jsonl")

    def test_missing_review_row_is_rejected(self):
        sheet = self.root / "review.csv"
        export_review_sheet(self.source, sheet)
        with sheet.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
            fields = rows[0].keys()
        rows = rows[:1]
        rows[0]["decision"] = "reject"
        with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fields))
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "Every example"):
            apply_review_sheet(self.source, sheet, self.root / "out.jsonl")


if __name__ == "__main__":
    unittest.main()
