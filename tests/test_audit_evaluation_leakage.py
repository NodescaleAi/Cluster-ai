import json
import tempfile
import unittest
from pathlib import Path

from audit_evaluation_leakage import audit_leakage


def training_record(prompt, answer):
    return {
        "metadata": {
            "dataset_id": "cluster-native-v1",
            "source": "Original seed conversation authored specifically for the Cluster AI project",
            "license": "Project-authored",
            "permission_basis": "created_by_contributor",
            "review_status": "approved",
        },
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
    }


def benchmark_record(prompt, answer):
    return {
        "id": "eval-1",
        "language": "en",
        "prompt": prompt,
        "reference_answer": answer,
        "rubric": ["Answer is accurate and clear."],
        "source": {"id": "original-1", "license": "Project-authored", "attribution": "Created for evaluation"},
        "review_status": "approved",
        "review_notes": "Reviewed for correctness, privacy, safety, language, and rights.",
        "reviewer_id": "unit-test-reviewer",
        "reviewed_at": "2026-12-20",
        "review_checklist": {
            "language_quality": True,
            "factual_accuracy": True,
            "rubric_fit": True,
            "privacy": True,
            "rights": True,
        },
    }


class EvaluationLeakageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.train = self.root / "train.jsonl"
        self.benchmark = self.root / "benchmark.jsonl"

    def write(self, path, records):
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")

    def test_passes_when_heldout_text_is_disjoint(self):
        self.write(self.train, [training_record("Explain tokens.", "Tokens represent text.")])
        self.write(self.benchmark, [benchmark_record("What is a parser?", "A parser analyzes structure.")])
        report = audit_leakage(self.train, self.benchmark)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["exact_text_overlaps"], [])

    def test_detects_normalized_prompt_overlap(self):
        self.write(self.train, [training_record("Explain   tokens.", "Tokens represent text.")])
        self.write(self.benchmark, [benchmark_record(" explain tokens. ", "A different reference answer.")])
        report = audit_leakage(self.train, self.benchmark)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["exact_text_overlaps"][0]["field"], "prompt")

    def test_detects_reference_answer_overlap(self):
        self.write(self.train, [training_record("Explain tokens.", "Tokens represent text.")])
        self.write(self.benchmark, [benchmark_record("What is a parser?", "tokens represent text.")])
        report = audit_leakage(self.train, self.benchmark)
        self.assertEqual(report["exact_text_overlaps"][0]["field"], "reference_answer")

    def test_flags_near_duplicate_heldout_text_for_review(self):
        training_text = "A sufficiently long explanation about tokenizer byte encoding and Unicode round trips."
        benchmark_text = "A sufficiently long explanation about tokenizer byte encoding and Unicode round trips!"
        self.write(self.train, [training_record("Explain this tokenizer behavior in detail.", training_text)])
        self.write(self.benchmark, [benchmark_record("What is a parser?", benchmark_text)])
        report = audit_leakage(self.train, self.benchmark)
        self.assertEqual(report["status"], "failed")
        self.assertTrue(report["near_duplicate_candidates"][0]["review_required"])

    def test_rejects_unapproved_benchmark(self):
        self.write(self.train, [training_record("Explain tokens.", "Tokens represent text.")])
        row = benchmark_record("What is a parser?", "A parser analyzes structure.")
        row["review_status"] = "pending"
        self.write(self.benchmark, [row])
        with self.assertRaisesRegex(ValueError, "not approved"):
            audit_leakage(self.train, self.benchmark)

    def test_rejects_evaluation_data_in_training_input(self):
        row = training_record("Explain tokens.", "Tokens represent text.")
        row["metadata"]["evaluation_only"] = True
        self.write(self.train, [row])
        self.write(self.benchmark, [benchmark_record("What is a parser?", "A parser analyzes structure.")])
        with self.assertRaisesRegex(ValueError, "evaluation-only"):
            audit_leakage(self.train, self.benchmark)


if __name__ == "__main__":
    unittest.main()
