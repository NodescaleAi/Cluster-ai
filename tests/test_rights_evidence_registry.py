import json
import tempfile
import unittest
from pathlib import Path

from rights_evidence_registry import audit_registry, build_registry


def fixture_record():
    return {
        "metadata": {
            "dataset_id": "cluster-native-test",
            "example_id": "test-001",
            "source": "Original test fixture authored for Cluster AI",
            "author": "project owner",
            "permission_basis": "created_by_contributor",
            "license": "Owner-declared internal use only",
        },
        "messages": [
            {"role": "user", "content": "Question?"},
            {"role": "assistant", "content": "Answer."},
        ],
    }


class RightsEvidenceRegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = self.root / "data.jsonl"
        self.registry = self.root / "rights.json"
        self.dataset.write_text(json.dumps(fixture_record()) + "\n", encoding="utf-8")
        self.registry.write_text(json.dumps(build_registry(self.dataset)), encoding="utf-8")

    def load_registry(self):
        return json.loads(self.registry.read_text(encoding="utf-8"))

    def save_registry(self, value):
        self.registry.write_text(json.dumps(value), encoding="utf-8")

    def test_init_marks_owner_declaration_without_independent_clearance(self):
        entry = self.load_registry()["records"][0]
        self.assertEqual(entry["rights_state"], "owner_declared")
        self.assertEqual(entry["review"]["decision"], "pending")
        self.assertFalse(audit_registry(self.dataset, self.registry, "internal_training")["passed"])

    def test_record_change_invalidates_registry_hash(self):
        record = fixture_record()
        record["messages"][0]["content"] = "Changed question?"
        self.dataset.write_text(json.dumps(record) + "\n", encoding="utf-8")
        report = audit_registry(self.dataset, self.registry)
        self.assertFalse(report["passed"])
        self.assertIn("test-001: record_hash_mismatch", report["blockers"])

    def test_internal_training_requires_distinct_reviewer_and_evidence(self):
        registry = self.load_registry()
        entry = registry["records"][0]
        entry["rights_state"] = "cleared_internal_training"
        entry["evidence"] = [{"evidence_id": "ev-001", "type": "original_source", "reference": "repo://source"}]
        entry["permitted_scopes"] = ["internal_training"]
        entry["review"] = {
            "reviewer_name": "Independent Reviewer",
            "reviewer_role": "Licensing reviewer",
            "reviewer_relationship": "independent",
            "reviewed_at_utc": "2026-12-22T10:00:00Z",
            "decision": "approve",
            "rationale": "Inspected the referenced original-source evidence for internal training scope.",
            "evidence_references_reviewed": ["ev-001"],
        }
        self.save_registry(registry)
        self.assertTrue(audit_registry(self.dataset, self.registry, "internal_training")["passed"])

    def test_owner_cannot_be_marked_independent_reviewer(self):
        registry = self.load_registry()
        entry = registry["records"][0]
        entry["rights_state"] = "cleared_internal_training"
        entry["evidence"] = [{"evidence_id": "ev-001", "type": "original_source", "reference": "repo://source"}]
        entry["permitted_scopes"] = ["internal_training"]
        entry["review"] = {
            "reviewer_name": "project_owner",
            "reviewer_role": "Owner",
            "reviewer_relationship": "project_owner",
            "reviewed_at_utc": "2026-12-22T10:00:00Z",
            "decision": "approve",
            "rationale": "I approve.",
            "evidence_references_reviewed": ["ev-001"],
        }
        self.save_registry(registry)
        report = audit_registry(self.dataset, self.registry, "internal_training")
        self.assertFalse(report["passed"])
        self.assertTrue(any("independent_evidence_review_incomplete" in x for x in report["blockers"]))

    def test_public_release_is_a_separate_scope(self):
        registry = self.load_registry()
        entry = registry["records"][0]
        entry["rights_state"] = "cleared_internal_training"
        entry["evidence"] = [{"evidence_id": "ev-001", "type": "original_source", "reference": "repo://source"}]
        entry["permitted_scopes"] = ["internal_training"]
        self.save_registry(registry)
        report = audit_registry(self.dataset, self.registry, "public_distribution")
        self.assertFalse(report["passed"])
        self.assertTrue(any("rights_state_not_cleared_public_distribution" in x for x in report["blockers"]))


if __name__ == "__main__":
    unittest.main()
