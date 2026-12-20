import csv
import json
import tempfile
import unittest
from pathlib import Path

from review_native_dataset import export_review_sheet
from scripts.verify_native_review_pack import verify_review_pack


class ReviewPackVerificationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "source.jsonl"
        self.sheet = self.root / "review.csv"
        records = [
            {
                "metadata": {
                    "example_id": "sample-1",
                    "language": "en",
                    "topic_tags": ["ai_fundamentals"],
                },
                "messages": [
                    {"role": "user", "content": "What is AI?"},
                    {"role": "assistant", "content": "A field of computing."},
                ],
            },
            {
                "metadata": {
                    "example_id": "sample-2",
                    "language": "hi",
                    "topic_tags": ["assistant_behavior"],
                },
                "messages": [
                    {"role": "user", "content": "नमस्ते"},
                    {"role": "assistant", "content": "नमस्ते!"},
                ],
            },
        ]
        self.source.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
            encoding="utf-8",
        )
        export_review_sheet(self.source, self.sheet)

    def tearDown(self):
        self.temp.cleanup()

    def test_valid_export_has_all_records_and_no_decisions(self):
        report = verify_review_pack(self.source, self.sheet)
        self.assertEqual(report, {
            "verified": True, "record_count": 2, "decisions_present": 0
        })

    def test_rejects_filled_approval_cell(self):
        with self.sheet.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            fields = reader.fieldnames
        rows[0]["decision"] = "approve"
        with self.sheet.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "decision must be blank"):
            verify_review_pack(self.source, self.sheet)

    def test_rejects_missing_record(self):
        with self.sheet.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            fields = reader.fieldnames
        with self.sheet.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerow(rows[0])
        with self.assertRaisesRegex(ValueError, "missing records"):
            verify_review_pack(self.source, self.sheet)

    def test_rejects_modified_conversation(self):
        with self.sheet.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            fields = reader.fieldnames
        rows[0]["conversation"] = "ASSISTANT: edited"
        with self.sheet.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "conversation mismatch"):
            verify_review_pack(self.source, self.sheet)


if __name__ == "__main__":
    unittest.main()
