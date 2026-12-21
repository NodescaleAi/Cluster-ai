import json
import tempfile
import unittest
from pathlib import Path

from audit_native_dataset import audit_file


def item(index, language="en", status="pending_human_review"):
    metadata = {
        "dataset_id": "cluster-native-v1",
        "example_id": f"native-{index}",
        "source": "Original seed conversation authored specifically for the Cluster AI project",
        "author": "Cluster AI synthetic test author",
        "license": "Project-owned original fixture; training permitted",
        "permission_basis": "created_by_contributor",
        "review_status": status,
        "language": language,
        "topic_tags": ["ai_fundamentals"],
        "topic_tag_status": "human_reviewed" if status == "approved" else "proposed_pending_human_review",
        "review_checklist": {
            "topic_tags": True, "correctness": True, "privacy": True,
            "safety": True, "language_quality": True, "rights": True,
        } if status == "approved" else {},
    }
    if status == "approved":
        metadata["review_audit"] = {
            "reviewer_alias": "project-owner",
            "reviewed_at_utc": "2026-12-21T10:00:00Z",
            "decision": "approve",
            "decision_reason": "Reviewed the fixture and verified all required checks.",
        }
    return {
        "metadata": metadata,
        "messages": [
            {"role": "user", "content": f"Question {index}?"},
            {"role": "assistant", "content": f"Answer {index}."},
        ],
    }


class NativeAuditTests(unittest.TestCase):
    def write(self, rows):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "data.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_pending_native_data_passes_audit_but_is_not_training_ready(self):
        row = item(1, "en")
        row["metadata"]["license"] = "All rights reserved; redistribution license pending project-owner decision"
        report = audit_file(self.write([row, item(2, "hi")]))
        self.assertTrue(report["passed"])
        self.assertFalse(report["training_ready"])
        self.assertEqual(report["total_records"], 2)
        self.assertEqual(report["language_counts"], {"en": 1, "hi": 1})
        self.assertEqual(report["unresolved_rights_records"], 1)
        self.assertEqual(report["license_counts"][row["metadata"]["license"]], 1)

    def test_approved_native_data_is_training_ready_at_audit_level(self):
        report = audit_file(self.write([item(1, status="approved")]))
        self.assertTrue(report["training_ready"])

    def test_approved_record_with_pending_license_is_rejected(self):
        row = item(1, status="approved")
        row["metadata"]["license"] = "All rights reserved; redistribution license pending project-owner decision"
        report = audit_file(self.write([row]))
        self.assertFalse(report["passed"])
        self.assertFalse(report["training_ready"])
        self.assertTrue(any("unresolved license/rights decision" in error for error in report["errors"]))

    def test_approved_record_without_review_evidence_is_not_training_ready(self):
        row = item(1, status="approved")
        row["metadata"]["review_checklist"] = {}
        report = audit_file(self.write([row]))
        self.assertFalse(report["training_ready"])
        self.assertTrue(any("missing explicit review checks" in error for error in report["errors"]))

    def test_approved_record_without_audit_trail_is_rejected(self):
        row = item(1, status="approved")
        del row["metadata"]["review_audit"]
        report = audit_file(self.write([row]))
        self.assertFalse(report["passed"])
        self.assertTrue(any("missing valid reviewer alias" in error for error in report["errors"]))

    def test_rejects_third_party_dataset_id_or_source(self):
        row = item(1)
        row["metadata"]["dataset_id"] = "oasst1"
        report = audit_file(self.write([row]))
        self.assertFalse(report["passed"])
        self.assertTrue(any("dataset_id" in error for error in report["errors"]))

    def test_detects_duplicate_conversations(self):
        row = item(1)
        report = audit_file(self.write([row, row]))
        self.assertFalse(report["passed"])
        self.assertTrue(any("duplicate" in error for error in report["errors"]))

    def test_accepts_original_contributor_content_with_permission_declaration(self):
        row = item(9, status="pending_human_review")
        row["metadata"]["source"] = "Original contributor-authored content submitted specifically for Cluster AI"
        row["metadata"]["permission_basis"] = "written_permission"
        row["metadata"]["author"] = "contributor-test"
        row["metadata"]["source_notes"] = "Contributor states this is original work."
        report = audit_file(self.write([row]))
        self.assertTrue(report["passed"])
        self.assertFalse(report["training_ready"])


if __name__ == "__main__":
    unittest.main()
