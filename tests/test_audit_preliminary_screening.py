import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_preliminary_screening import audit_file


def record(example_id="x", human="pending", content_review=None, rights="pending"):
    review = {
        "status": "preliminary_pass",
        "reviewer": "AI editorial screening",
        "reviewed_at_utc": "2026-12-21T20:16:00Z",
        "scope": "surface-level clarity and safety screening",
        "note": "This is not independent fact-checking, human approval, or rights clearance.",
        "rights_clearance": rights,
        "human_content_approval": human,
    }
    metadata = {"example_id": example_id, "ai_preliminary_review": review}
    if content_review is not None:
        metadata["content_review"] = content_review
    return {"metadata": metadata, "messages": []}


class PreliminaryScreeningAuditTests(unittest.TestCase):
    def audit(self, records):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            path.write_text("".join(json.dumps(item) + "\\n" for item in records), encoding="utf-8")
            return audit_file(path)

    def test_pending_human_and_rights_pass(self):
        report = self.audit([record()])
        self.assertTrue(report["passed"])
        self.assertFalse(report["training_authorized"])

    def test_separate_content_only_approval_is_reflected(self):
        content = {"status": "approved", "scope": "content_only", "decision": "approve"}
        report = self.audit([record(human="approved", content_review=content)])
        self.assertTrue(report["passed"])

    def test_ai_screen_cannot_clear_rights(self):
        report = self.audit([record(rights="cleared")])
        self.assertFalse(report["passed"])

    def test_inconsistent_human_approval_fails(self):
        content = {"status": "approved", "scope": "content_only", "decision": "approve"}
        report = self.audit([record(human="pending", content_review=content)])
        self.assertFalse(report["passed"])

    def test_duplicate_ids_fail(self):
        report = self.audit([record(), record()])
        self.assertFalse(report["passed"])


if __name__ == "__main__":
    unittest.main()
