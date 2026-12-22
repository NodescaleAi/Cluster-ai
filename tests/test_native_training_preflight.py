import json
import tempfile
import unittest
from pathlib import Path

from native_training_preflight import run_preflight
from rights_evidence_registry import build_registry


def record(item_id, status="approved"):
    return {
        "metadata": {
            "dataset_id": "cluster-native-v1",
            "example_id": item_id,
            "source": "Original seed conversation authored specifically for the Cluster AI project",
            "author": "Cluster AI project seed content",
            "license": "Project-owned original fixture",
            "permission_basis": "created_by_contributor",
            "review_status": status,
            "language": "en",
            "topic_tags": ["ai_fundamentals"],
            "topic_tag_status": "human_reviewed" if status == "approved" else "proposed_pending_human_review",
            "review_checklist": {
                "topic_tags": True, "correctness": True, "privacy": True,
                "safety": True, "language_quality": True, "rights": True,
            } if status == "approved" else {},
            **({
                "review_audit": {
                    "reviewer_alias": "fixture-reviewer",
                    "reviewed_at_utc": "2026-12-21T10:00:00Z",
                    "decision": "approve",
                    "decision_reason": "Synthetic test fixture with all required checks.",
                }
            } if status == "approved" else {}),
        },
        "messages": [
            {"role": "user", "content": "What is a model?"},
            {"role": "assistant", "content": "A model learns patterns from examples."},
        ],
    }


class NativeTrainingPreflightTests(unittest.TestCase):
    def write_inputs(self, root, status):
        dataset = root / "native.jsonl"
        dataset.write_text(json.dumps(record("fixture-1", status)) + "\n", encoding="utf-8")
        config = root / "native_cpu.json"
        config.write_text(json.dumps({
            "dataset_id": "cluster-native-v1",
            "data_path": "data/native/native_pretrain.txt",
            "data_manifest_path": "artifacts/native_corpus_manifest.json",
            "max_steps": 100,
        }), encoding="utf-8")
        rights_registry = root / "rights_registry.json"
        registry = build_registry(dataset)
        if status == "approved":
            for entry in registry["records"]:
                entry["rights_state"] = "cleared_internal_training"
                entry["evidence"] = [{
                    "evidence_id": "fixture-evidence-1",
                    "type": "original_source",
                    "reference": "fixture://original-source",
                }]
                entry["permitted_scopes"] = ["internal_training"]
                entry["review"] = {
                    "reviewer_name": "Independent Fixture Reviewer",
                    "reviewer_role": "Licensing reviewer",
                    "reviewer_relationship": "independent",
                    "reviewed_at_utc": "2026-12-22T10:00:00Z",
                    "decision": "approve",
                    "rationale": "Synthetic test fixture only.",
                    "evidence_references_reviewed": ["fixture-evidence-1"],
                }
        rights_registry.write_text(json.dumps(registry), encoding="utf-8")
        return dataset, config, rights_registry

    def test_pending_dataset_blocks_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, config, rights_registry = self.write_inputs(root, "pending_human_review")
            report = run_preflight(dataset, config, rights_registry)
            self.assertFalse(report["training_ready"])
            self.assertEqual(report["status"], "blocked")
            self.assertTrue(any("pending or unapproved" in item for item in report["blockers"]))

    def test_approved_dataset_and_matching_config_pass_preflight(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, config, rights_registry = self.write_inputs(root, "approved")
            report = run_preflight(dataset, config, rights_registry)
            self.assertTrue(report["training_ready"])
            self.assertEqual(report["status"], "ready_for_corpus_preparation")
            self.assertFalse(report["blockers"])

    def test_dataset_config_mismatch_blocks_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, config, rights_registry = self.write_inputs(root, "approved")
            config.write_text(json.dumps({
                "dataset_id": "not-native",
                "data_path": "corpus.txt",
                "data_manifest_path": "manifest.json",
                "max_steps": 100,
            }), encoding="utf-8")
            report = run_preflight(dataset, config, rights_registry)
            self.assertFalse(report["training_ready"])
            self.assertTrue(any("dataset_id" in item for item in report["blockers"]))


if __name__ == "__main__":
    unittest.main()
