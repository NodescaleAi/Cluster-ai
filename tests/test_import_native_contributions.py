import csv
import json
import tempfile
import unittest
from pathlib import Path

from import_native_contributions import convert_rows


FIELDS = ["slot_id", "language", "writing_script", "topic", "question", "answer",
          "contributor_id", "permission_basis", "rights_statement", "source_notes"]


def row(**overrides):
    value = {
        "slot_id": "en-ai_fundamentals", "language": "en", "writing_script": "Latin",
        "topic": "ai_fundamentals", "question": "What is a model?",
        "answer": "A model is a system that learns patterns from data.",
        "contributor_id": "contributor-1", "permission_basis": "created_by_contributor",
        "rights_statement": "I wrote this answer and grant permission for project review.",
        "source_notes": "Written from my own knowledge.",
    }
    value.update(overrides)
    return value


class ImportNativeContributionsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.sheet = self.root / "contrib.csv"
        self.existing = self.root / "existing.jsonl"
        self.existing.write_text("", encoding="utf-8")

    def write_sheet(self, rows):
        with self.sheet.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def test_imports_only_completed_rows_and_keeps_pending(self):
        self.write_sheet([row(), row(slot_id="blank", question="", answer="")])
        records = convert_rows(self.sheet, existing=self.existing)
        self.assertEqual(len(records), 1)
        meta = records[0]["metadata"]
        self.assertEqual(meta["review_status"], "pending_human_review")
        self.assertEqual(meta["writing_script"], "Latin")
        self.assertEqual(meta["topic_tag_status"], "proposed_pending_human_review")

    def test_rejects_hindi_written_in_latin_template_slot(self):
        self.write_sheet([row(language="hi", writing_script="Latin")])
        with self.assertRaisesRegex(ValueError, "language/script pairing"):
            convert_rows(self.sheet, existing=self.existing)

    def test_rejects_missing_rights_declaration(self):
        self.write_sheet([row(rights_statement="")])
        with self.assertRaisesRegex(ValueError, "rights_statement"):
            convert_rows(self.sheet, existing=self.existing)

    def test_rejects_duplicate_content(self):
        self.write_sheet([row(), row(slot_id="second")])
        with self.assertRaisesRegex(ValueError, "duplicate conversation"):
            convert_rows(self.sheet, existing=self.existing)

    def test_reimporting_same_rows_is_idempotent(self):
        self.write_sheet([row()])
        first = convert_rows(self.sheet, existing=self.existing)
        combined = self.root / "combined.jsonl"
        combined.write_text("".join(json.dumps(item, ensure_ascii=False) + "\\n" for item in first), encoding="utf-8")
        second = convert_rows(self.sheet, existing=combined)
        self.assertEqual(second, first)

    def test_same_id_with_changed_content_is_rejected(self):
        self.write_sheet([row()])
        first = convert_rows(self.sheet, existing=self.existing)
        combined = self.root / "combined.jsonl"
        combined.write_text("".join(json.dumps(item, ensure_ascii=False) + "\\n" for item in first), encoding="utf-8")
        self.write_sheet([row(answer="A changed answer.")])
        with self.assertRaisesRegex(ValueError, "already exists with different content"):
            convert_rows(self.sheet, existing=combined)

    def test_rejects_unsupported_topic(self):
        self.write_sheet([row(topic="other")])
        with self.assertRaisesRegex(ValueError, "unsupported topic"):
            convert_rows(self.sheet, existing=self.existing)


if __name__ == "__main__":
    unittest.main()
