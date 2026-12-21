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

    def _load_rows(self, sheet):
        with sheet.open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    def _write_rows(self, sheet, rows):
        with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def _complete_approval(self, row):
        row.update({
            "decision": "approve",
            "topic_tags_checked": "yes",
            "correctness_checked": "yes",
            "privacy_checked": "yes",
            "safety_checked": "yes",
            "language_checked": "yes",
            "rights_confirmed": "yes",
            "reviewer_alias": "project-owner",
            "reviewed_at_utc": "2026-12-21T10:00:00Z",
            "decision_reason": "Reviewed content and confirmed the required checks and rights basis.",
            "rights_independently_verified": "yes",
            "rights_basis": "written_permission",
            "rights_evidence_ref": "permission-record-001",
            "rights_scope": "internal_training_only",
            "rights_reviewer_alias": "responsible-adult-reviewer",
            "rights_reviewed_at_utc": "2026-12-21T10:00:00Z",
        })

    def test_export_contains_all_records_and_blank_decisions(self):
        sheet = self.root / "review.csv"
        self.assertEqual(export_review_sheet(self.source, sheet), 2)
        rows = self._load_rows(sheet)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["decision"], "")
        self.assertEqual(rows[0]["reviewer_alias"], "")
        self.assertIn("USER: Question?", rows[0]["conversation"])

    def test_approval_requires_all_review_gates_and_writes_audit_trail(self):
        sheet = self.root / "review.csv"
        export_review_sheet(self.source, sheet)
        rows = self._load_rows(sheet)
        for row in rows:
            self._complete_approval(row)
        self._write_rows(sheet, rows)

        output = self.root / "reviewed.jsonl"
        self.assertEqual(apply_review_sheet(self.source, sheet, output), 2)
        result = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertTrue(all(x["metadata"]["review_status"] == "approved" for x in result))
        self.assertTrue(all(x["metadata"]["topic_tag_status"] == "human_reviewed" for x in result))
        audit = result[0]["metadata"]["review_audit"]
        self.assertEqual(audit["reviewer_alias"], "project-owner")
        self.assertEqual(audit["reviewed_at_utc"], "2026-12-21T10:00:00Z")
        self.assertEqual(audit["decision"], "approve")

    def test_approval_without_rights_confirmation_is_rejected(self):
        sheet = self.root / "review.csv"
        export_review_sheet(self.source, sheet)
        rows = self._load_rows(sheet)
        for row in rows:
            self._complete_approval(row)
            row["rights_confirmed"] = "no"
        self._write_rows(sheet, rows)
        with self.assertRaisesRegex(ValueError, "rights_confirmed"):
            apply_review_sheet(self.source, sheet, self.root / "out.jsonl")


    def test_ai_generated_candidate_requires_documented_rights_evidence(self):
        rows = [record("cnv2-001"), record("cnv2-002")]
        for row in rows:
            row["metadata"].update({
                "dataset_id": "cluster-native-v2-candidates",
                "permission_basis": "ai_generated_original_draft",
                "license": "No training authorization asserted; decision required",
            })
        self.source.write_text("\\n".join(json.dumps(x) for x in rows) + "\\n", encoding="utf-8")
        sheet = self.root / "review.csv"
        export_review_sheet(self.source, sheet)
        reviewed = self._load_rows(sheet)
        for row in reviewed:
            self._complete_approval(row)
        reviewed[0]["rights_evidence_ref"] = ""
        self._write_rows(sheet, reviewed)
        with self.assertRaisesRegex(ValueError, "rights_evidence_ref"):
            apply_review_sheet(self.source, sheet, self.root / "reviewed.jsonl")

    def test_ai_generated_candidate_records_human_rights_declaration(self):
        rows = [record("cnv2-001"), record("cnv2-002")]
        for row in rows:
            row["metadata"].update({
                "dataset_id": "cluster-native-v2-candidates",
                "permission_basis": "ai_generated_original_draft",
                "license": "No training authorization asserted; decision required",
            })
        self.source.write_text("\\n".join(json.dumps(x) for x in rows) + "\\n", encoding="utf-8")
        sheet = self.root / "review.csv"
        export_review_sheet(self.source, sheet)
        reviewed = self._load_rows(sheet)
        for row in reviewed:
            self._complete_approval(row)
        self._write_rows(sheet, reviewed)
        output = self.root / "reviewed.jsonl"
        self.assertEqual(apply_review_sheet(self.source, sheet, output), 2)
        result = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        rights = result[0]["metadata"]["rights_review"]
        self.assertEqual(rights["status"], "cleared_by_human_declaration")
        self.assertEqual(rights["evidence_reference"], "permission-record-001")
        self.assertIn("Human-declared training permission basis", result[0]["metadata"]["license"])

    def test_missing_review_row_is_rejected(self):
        sheet = self.root / "review.csv"
        export_review_sheet(self.source, sheet)
        rows = self._load_rows(sheet)[:1]
        rows[0]["decision"] = "reject"
        rows[0]["reviewer_alias"] = "project-owner"
        rows[0]["reviewed_at_utc"] = "2026-12-21T10:00:00Z"
        rows[0]["decision_reason"] = "Rejected after review."
        self._write_rows(sheet, rows)
        with self.assertRaisesRegex(ValueError, "Every example"):
            apply_review_sheet(self.source, sheet, self.root / "out.jsonl")

    def test_approval_requires_reviewer_identity_and_reason(self):
        sheet = self.root / "review.csv"
        export_review_sheet(self.source, sheet)
        rows = self._load_rows(sheet)
        for row in rows:
            self._complete_approval(row)
        rows[0]["reviewer_alias"] = ""
        self._write_rows(sheet, rows)
        with self.assertRaisesRegex(ValueError, "reviewer_alias is required"):
            apply_review_sheet(self.source, sheet, self.root / "out.jsonl")

    def test_timestamp_must_be_timezone_aware_utc(self):
        sheet = self.root / "review.csv"
        export_review_sheet(self.source, sheet)
        rows = self._load_rows(sheet)
        for row in rows:
            self._complete_approval(row)
        rows[0]["reviewed_at_utc"] = "2026-12-21T10:00:00"
        self._write_rows(sheet, rows)
        with self.assertRaisesRegex(ValueError, "UTC timezone"):
            apply_review_sheet(self.source, sheet, self.root / "out.jsonl")

    def test_rejections_also_require_a_reason_and_auditor(self):
        sheet = self.root / "review.csv"
        export_review_sheet(self.source, sheet)
        rows = self._load_rows(sheet)
        for row in rows:
            row.update({
                "decision": "reject",
                "reviewer_alias": "project-owner",
                "reviewed_at_utc": "2026-12-21T10:00:00Z",
                "decision_reason": "Rejected: source rights not established.",
            })
        self._write_rows(sheet, rows)
        output = self.root / "reviewed.jsonl"
        self.assertEqual(apply_review_sheet(self.source, sheet, output), 0)
        result = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertTrue(all(x["metadata"]["review_status"] == "rejected" for x in result))
        self.assertTrue(all(x["metadata"]["review_audit"]["decision"] == "reject" for x in result))


if __name__ == "__main__":
    unittest.main()
