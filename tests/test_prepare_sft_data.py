import json
import tempfile
import unittest
from pathlib import Path

from prepare_sft_data import split_records


def record(index):
    return {
        "metadata": {
            "dataset_id": "fixture-v1", "source": "Test fixture",
            "license": "CC0-1.0", "permission_basis": "created_by_contributor",
            "review_status": "approved",
        },
        "messages": [
            {"role": "user", "content": f"Question {index}?"},
            {"role": "assistant", "content": f"Answer {index}."},
        ],
    }


class SFTSplitTests(unittest.TestCase):
    def write_source(self, directory, records):
        path = Path(directory) / "source.jsonl"
        path.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
        return path

    def test_split_is_deterministic_and_disjoint(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self.write_source(directory, [record(i) for i in range(20)])
            train_a, val_a = split_records(source, 0.2, 7)
            train_b, val_b = split_records(source, 0.2, 7)
            self.assertEqual(train_a, train_b)
            self.assertEqual(val_a, val_b)
            train_ids = {item["messages"][0]["content"] for item in train_a}
            val_ids = {item["messages"][0]["content"] for item in val_a}
            self.assertFalse(train_ids & val_ids)
            self.assertEqual(len(val_a), 4)

    def test_language_stratified_split_keeps_languages_in_both_sets(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = [record(i) for i in range(8)]
            for index, row in enumerate(rows):
                row["metadata"]["language"] = "hi" if index < 4 else "en"
            source = self.write_source(directory, rows)
            train, validation = split_records(source, 0.25, 11, stratify_language=True)
            train_languages = {row["metadata"]["language"] for row in train}
            validation_languages = {row["metadata"]["language"] for row in validation}
            self.assertEqual(train_languages, {"en", "hi"})
            self.assertEqual(validation_languages, {"en", "hi"})

    def test_language_stratification_keeps_singleton_language_in_train(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = [record(i) for i in range(4)]
            for index, row in enumerate(rows):
                row["metadata"]["language"] = "rare" if index == 0 else "en"
            source = self.write_source(directory, rows)
            train, validation = split_records(source, 0.25, 11, stratify_language=True)
            self.assertIn("rare", {row["metadata"]["language"] for row in train})
            self.assertNotIn("rare", {row["metadata"]["language"] for row in validation})

    def test_rejects_duplicate_or_unapproved_data(self):
        with tempfile.TemporaryDirectory() as directory:
            item = record(1)
            source = self.write_source(directory, [item, item])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                split_records(source)

    def test_rejects_evaluation_only_records(self):
        with tempfile.TemporaryDirectory() as directory:
            item = record(1)
            item["metadata"]["split"] = "evaluation"
            source = self.write_source(directory, [item, record(2)])
            with self.assertRaisesRegex(ValueError, "evaluation-only"):
                split_records(source)

    def test_rejects_evaluation_only_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            item = record(1)
            item["metadata"]["evaluation_only"] = True
            source = self.write_source(directory, [item, record(2)])
            with self.assertRaisesRegex(ValueError, "evaluation-only"):
                split_records(source)

    def test_requires_at_least_two_records(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self.write_source(directory, [record(1)])
            with self.assertRaisesRegex(ValueError, "at least two"):
                split_records(source)

    def test_rejects_out_of_range_fraction(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self.write_source(directory, [record(1), record(2)])
            with self.assertRaisesRegex(ValueError, "between"):
                split_records(source, 0.01)


if __name__ == "__main__":
    unittest.main()
