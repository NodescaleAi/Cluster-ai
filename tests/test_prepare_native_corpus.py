import json
import tempfile
import unittest
from pathlib import Path

from prepare_native_corpus import prepare


def record(index, status="approved"):
    return {
        "metadata": {
            "dataset_id": "cluster-native-v1",
            "example_id": f"native-{index}",
            "source": "Original seed conversation authored specifically for the Cluster AI project",
            "author": "Cluster AI synthetic test author",
            "license": "Project-owned original content; internal model training permitted",
            "permission_basis": "created_by_contributor",
            "review_status": status,
            "language": "en",
            "topic_tags": ["ai_fundamentals"],
            "topic_tag_status": "human_reviewed" if status == "approved" else "proposed_pending_human_review",
            "review_checklist": {
                "topic_tags": status == "approved",
                "correctness": status == "approved",
                "privacy": status == "approved",
                "safety": status == "approved",
                "language_quality": status == "approved",
                "rights": status == "approved",
            },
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
            {"role": "user", "content": f"Question {index}?"},
            {"role": "assistant", "content": f"Answer {index}."},
        ],
    }


class NativeCorpusPreparationTests(unittest.TestCase):
    def make_source(self, root, rows):
        source = root / "native.jsonl"
        source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return source

    def test_rejects_pending_review_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.make_source(root, [record(1, "pending_human_review")])
            with self.assertRaisesRegex(ValueError, "not training-ready"):
                prepare(source, root / "corpus.txt", root / "manifest.json")
            self.assertFalse((root / "corpus.txt").exists())

    def test_prepares_only_approved_native_conversations_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.make_source(root, [record(1), record(2)])
            manifest = prepare(source, root / "corpus.txt", root / "manifest.json")
            corpus = (root / "corpus.txt").read_text(encoding="utf-8")
            self.assertIn("### User:", corpus)
            self.assertIn("### Assistant:", corpus)
            self.assertIn("### End:", corpus)
            self.assertEqual(manifest["dataset_id"], "cluster-native-v1")
            self.assertTrue(manifest["training_ready"])
            self.assertEqual(manifest["conversation_records"], 2)
            self.assertEqual(manifest["transformation_version"], "native-chat-serialization-v1")
            self.assertEqual(len(manifest["transformation_spec_sha256"]), 64)

    def test_rejects_non_native_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = record(1)
            row["metadata"]["dataset_id"] = "external-data"
            source = self.make_source(root, [row])
            with self.assertRaisesRegex(ValueError, "audit failed"):
                prepare(source, root / "corpus.txt", root / "manifest.json")


if __name__ == "__main__":
    unittest.main()
