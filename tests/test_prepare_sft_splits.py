"""Tests for audited, deterministic conversation-level SFT splits."""
import json
import tempfile
import unittest
from pathlib import Path

from prepare_sft_splits import prepare_splits


def record(index):
    return {
        "metadata": {
            "dataset_id": "cluster-native-v1",
            "example_id": f"split-test-{index:03d}",
            "source": "Original seed conversation authored specifically for the Cluster AI project",
            "author": "Split test fixture",
            "license": "CC0-1.0",
            "permission_basis": "created_by_contributor",
            "review_status": "approved",
            "language": "en",
            "topic_tags": ["testing"],
            "topic_tag_status": "human_reviewed",
            "review_checklist": {
                "topic_tags": True, "correctness": True, "privacy": True,
                "safety": True, "language_quality": True, "rights": True,
            },
            "review_audit": {
                "reviewer_alias": "test_reviewer",
                "reviewed_at_utc": "2026-12-21T00:00:00Z",
                "decision": "approve",
                "decision_reason": "Synthetic test record.",
            },
        },
        "messages": [
            {"role": "user", "content": f"Question {index}?"},
            {"role": "assistant", "content": f"Answer {index}."},
        ],
    }


class SFTSplitTests(unittest.TestCase):
    def test_split_is_deterministic_and_conversation_disjoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            source.write_text("".join(json.dumps(record(i)) + "\n" for i in range(10)), encoding="utf-8")
            first = prepare_splits(source, root / "train1.jsonl", root / "val1.jsonl", seed=5)
            second = prepare_splits(source, root / "train2.jsonl", root / "val2.jsonl", seed=5)
            self.assertEqual(first["train_example_ids"], second["train_example_ids"])
            self.assertEqual(first["validation_example_ids"], second["validation_example_ids"])
            self.assertFalse(set(first["train_example_ids"]) & set(first["validation_example_ids"]))
            self.assertEqual(first["train_records"] + first["validation_records"], 10)

    def test_split_refuses_pending_rights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            item = record(1)
            item["metadata"]["license"] = "Rights pending"
            source = root / "source.jsonl"
            source.write_text(json.dumps(item) + "\n" + json.dumps(record(2)) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not approved and rights-cleared"):
                prepare_splits(source, root / "train.jsonl", root / "val.jsonl")

    def test_split_rejects_invalid_fraction_and_same_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            source.write_text(json.dumps(record(1)) + "\n" + json.dumps(record(2)) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare_splits(source, root / "same.jsonl", root / "same.jsonl")
            with self.assertRaises(ValueError):
                prepare_splits(source, root / "train.jsonl", root / "val.jsonl", validation_fraction=1.0)


if __name__ == "__main__":
    unittest.main()
