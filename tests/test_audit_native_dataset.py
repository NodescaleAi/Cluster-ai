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
        self.assertEqual(report["training_eligible_records"], 0)
        self.assertEqual(report["training_ineligible_records"], 2)
        self.assertEqual(report["license_counts"][row["metadata"]["license"]], 1)

    def test_approved_native_data_is_training_ready_at_audit_level(self):
        report = audit_file(self.write([item(1, status="approved")]))
        self.assertTrue(report["training_ready"])
        self.assertEqual(report["training_eligible_records"], 1)
        self.assertEqual(report["training_ineligible_records"], 0)
        self.assertEqual(report["training_eligible_example_ids"], ["native-1"])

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


    def test_accepts_ai_generated_candidate_dataset_as_pending_only(self):
        row = item(21)
        row["metadata"]["dataset_id"] = "cluster-native-v2-candidates"
        row["metadata"]["source"] = (
            "AI-generated original draft created specifically for the Cluster AI project; "
            "requires project-owner review"
        )
        row["metadata"]["author"] = "AI-generated draft; not human-authored"
        row["metadata"]["license"] = (
            "No training or redistribution authorization asserted; project-owner decision required"
        )
        row["metadata"]["permission_basis"] = "ai_generated_original_draft"
        report = audit_file(self.write([row]))
        self.assertTrue(report["passed"])
        self.assertFalse(report["training_ready"])
        self.assertEqual(report["dataset_id"], "cluster-native-v2-candidates")


    def test_approved_ai_generated_candidate_requires_rights_evidence(self):
        row = item(55, status="approved")
        row["metadata"]["dataset_id"] = "cluster-native-v2-candidates"
        row["metadata"]["source"] = (
            "AI-generated original draft created specifically for the Cluster AI project; "
            "requires project-owner review"
        )
        row["metadata"]["author"] = "AI-generated draft; not human-authored"
        row["metadata"]["permission_basis"] = "ai_generated_original_draft"
        row["metadata"]["license"] = "Human-declared permission; evidence recorded"
        report = audit_file(self.write([row]))
        self.assertFalse(report["passed"])
        self.assertTrue(any("AI-generated candidate approval requires documented rights basis" in error for error in report["errors"]))

    def test_rejects_mixed_native_dataset_ids(self):
        first = item(31)
        second = item(32)
        second["metadata"]["dataset_id"] = "cluster-native-v2-candidates"
        report = audit_file(self.write([first, second]))
        self.assertFalse(report["passed"])
        self.assertTrue(any("mixes multiple dataset_id" in error for error in report["errors"]))


    def test_accepts_v3_multi_turn_dialogue_candidates_as_pending_only(self):
        row = item(41)
        row["metadata"]["dataset_id"] = "cluster-native-v3-dialogue-candidates"
        row["metadata"]["source"] = (
            "AI-generated original multi-turn dialogue draft created specifically for the Cluster AI project; "
            "requires project-owner review"
        )
        row["metadata"]["author"] = "AI-generated draft; not human-authored"
        row["metadata"]["license"] = (
            "No training or redistribution authorization asserted; project-owner decision required"
        )
        row["metadata"]["permission_basis"] = "ai_generated_original_draft"
        row["messages"] = [
            {"role": "user", "content": "What is a unit test?"},
            {"role": "assistant", "content": "A unit test checks a small piece of code."},
            {"role": "user", "content": "Why use one?"},
            {"role": "assistant", "content": "It helps catch regressions early."},
        ]
        report = audit_file(self.write([row]))
        self.assertTrue(report["passed"])
        self.assertFalse(report["training_ready"])
        self.assertEqual(report["dataset_id"], "cluster-native-v3-dialogue-candidates")


    def test_content_approval_is_tracked_separately_from_pending_rights(self):
        row = item(77)
        metadata = row["metadata"]
        metadata.update({
            "dataset_id": "cluster-native-v4-dialogue-candidates",
            "source": (
                "AI-generated original multi-turn dialogue draft created specifically for the Cluster AI project; "
                "requires project-owner review"
            ),
            "author": "AI-generated draft; not human-authored",
            "license": "No training or redistribution authorization asserted; project-owner decision required",
            "permission_basis": "ai_generated_original_draft",
            "content_review_status": "approved",
            "content_review_checklist": {
                "topic_tags": True,
                "correctness": True,
                "privacy": True,
                "safety": True,
                "language_quality": True,
                "rights": False,
            },
            "content_review_audit": {
                "reviewer_alias": "project-owner",
                "reviewed_at_utc": "2026-12-22T10:21:00Z",
                "decision": "approve",
                "decision_reason": "Content reviewed and approved; rights remain a separate pending gate.",
            },
        })
        report = audit_file(self.write([row]))
        self.assertTrue(report["passed"])
        self.assertFalse(report["training_ready"])
        self.assertEqual(report["content_review_status_counts"], {"approved": 1})
        self.assertEqual(report["review_status_counts"], {"pending_human_review": 1})
        self.assertEqual(report["unresolved_rights_records"], 1)
        self.assertEqual(report["training_eligible_records"], 0)
        self.assertEqual(report["training_ineligible_records"], 1)
        self.assertIn("overall_review_not_approved", report["training_ineligible_details"][0]["blockers"])

    def test_content_approval_requires_separate_rights_gate(self):
        row = item(78)
        metadata = row["metadata"]
        metadata.update({
            "content_review_status": "approved",
            "content_review_checklist": {
                "topic_tags": True,
                "correctness": True,
                "privacy": True,
                "safety": True,
                "language_quality": True,
                "rights": True,
            },
            "content_review_audit": {
                "reviewer_alias": "project-owner",
                "reviewed_at_utc": "2026-12-22T10:21:00Z",
                "decision": "approve",
                "decision_reason": "Content approved.",
            },
        })
        report = audit_file(self.write([row]))
        self.assertFalse(report["passed"])
        self.assertTrue(any("rights as a separate gate" in error for error in report["errors"]))

if __name__ == "__main__":
    unittest.main()
