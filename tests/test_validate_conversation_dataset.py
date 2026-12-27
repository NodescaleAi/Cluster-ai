import json
import tempfile
import unittest
from pathlib import Path

from validate_conversation_dataset import validate_record, validate_file


def good_record():
    return {
        "metadata": {
            "dataset_id": "sample-v1",
            "source": "Contributor-created examples",
            "license": "CC0-1.0",
            "permission_basis": "created_by_contributor",
            "review_status": "approved",
        },
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there."},
        ],
    }


class ConversationDatasetValidationTests(unittest.TestCase):
    def test_approved_record_passes(self):
        errors, digest = validate_record(good_record())
        self.assertEqual(errors, [])
        self.assertTrue(digest)

    def test_explicit_consent_requires_structured_evidence_reference(self):
        record = good_record()
        record["metadata"]["permission_basis"] = "explicit_informed_consent"
        errors, _ = validate_record(record)
        self.assertTrue(any("consent_evidence is required" in error for error in errors))
        record["metadata"]["consent_evidence"] = {
            "evidence_type": "signed_consent_record",
            "evidence_reference": "private-review-record-001",
            "scope": "original conversation may be used for Cluster AI training",
            "recorded_at_utc": "2026-12-20T10:00:00Z",
        }
        errors, _ = validate_record(record)
        self.assertFalse(any("consent_evidence" in error for error in errors))

    def test_pending_review_is_rejected_by_default(self):
        record = good_record()
        record["metadata"]["review_status"] = "pending"
        errors, _ = validate_record(record)
        self.assertTrue(any("review_status" in error for error in errors))

    def test_missing_permission_metadata_is_rejected(self):
        record = good_record()
        del record["metadata"]["permission_basis"]
        errors, _ = validate_record(record)
        self.assertTrue(any("permission_basis" in error for error in errors))

    def test_non_alternating_roles_are_rejected(self):
        record = good_record()
        record["messages"].insert(1, {"role": "user", "content": "Another question"})
        errors, _ = validate_record(record)
        self.assertTrue(any("alternate" in error for error in errors))

    def test_assistant_only_is_rejected(self):
        record = good_record()
        record["messages"] = [{"role": "assistant", "content": "Hello"}]
        errors, _ = validate_record(record)
        self.assertTrue(errors)

    def test_duplicate_records_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversations.jsonl"
            row = json.dumps(good_record(), ensure_ascii=False)
            path.write_text(row + "\n" + row + "\n", encoding="utf-8")
            report = validate_file(path)
            self.assertEqual(report["accepted_records"], 1)
            self.assertEqual(report["rejected_records"], 1)
            self.assertEqual(report["duplicate_records"], 1)
            self.assertFalse(report["passed"])

    def test_invalid_json_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text("{broken\n", encoding="utf-8")
            report = validate_file(path)
            self.assertEqual(report["rejected_records"], 1)
            self.assertFalse(report["passed"])


if __name__ == "__main__":
    unittest.main()
