import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch

from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import ByteTokenizer
from evaluate_benchmark import run_evaluation


def benchmark_record(item_id="hi-001", status="approved"):
    return {
        "id": item_id,
        "language": "hi",
        "topics": ["geography"],
        "prompt": "भारत की राजधानी क्या है?",
        "reference_answer": "भारत की राजधानी नई दिल्ली है।",
        "rubric": ["उत्तर तथ्यात्मक रूप से सही हो", "हिंदी स्पष्ट हो"],
        "source": {
            "id": "unit-test-authored",
            "license": "CC0-1.0",
            "attribution": "Original unit-test fixture",
        },
        "review_status": status,
        "review_notes": "Reviewed as a structural test fixture." if status == "approved" else "",
        "reviewer_id": "unit-test-reviewer" if status == "approved" else "",
        "reviewed_at": "2026-12-20" if status == "approved" else "",
        "review_checklist": ({
            "language_quality": True, "factual_accuracy": True, "rubric_fit": True,
            "privacy": True, "rights": True,
        } if status == "approved" else {}),
    }


class BenchmarkEvaluationTests(unittest.TestCase):
    def test_generates_report_for_human_review(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {
                "vocab_size": 256, "block_size": 64, "n_embd": 8,
                "n_head": 2, "n_layer": 1, "dropout": 0.0,
            }
            model = ClusterLanguageModel(**config)
            checkpoint = root / "checkpoint.pt"
            torch.save({
                "model_config": config,
                "model_state_dict": model.state_dict(),
                "tokenizer": ByteTokenizer().to_dict(),
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "sft": {"stage": "test_fixture"},
            }, checkpoint)
            benchmark = root / "benchmark.jsonl"
            benchmark.write_text(json.dumps(benchmark_record(), ensure_ascii=False) + "\n", encoding="utf-8")
            output = root / "review.json"
            args = Namespace(
                checkpoint=checkpoint, benchmark=benchmark, output=output,
                max_new_tokens=3, temperature=1.0, top_k=8, seed=7, cpu=True,
                answer_key_output=None,
            )
            summary = run_evaluation(args)
            saved = json.loads(output.read_text(encoding="utf-8"))
            answer_key = json.loads((root / "review_answer_key.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "generated_for_human_review")
            self.assertEqual(saved["records"], 1)
            self.assertEqual(saved["results"][0]["id"], "hi-001")
            self.assertIn("generated_answer", saved["results"][0])
            self.assertIn("generation_diagnostics", saved["results"][0])
            self.assertEqual(saved["seed"], 7)
            self.assertEqual(saved["benchmark_schema_version"], 1)
            self.assertEqual(saved["safety_policy_version"], "cluster-safety-review-v1")
            self.assertEqual(saved["benchmark_snapshot_id"], saved["benchmark_sha256"])
            self.assertEqual(saved["language_record_counts"], {"hi": 1})
            self.assertEqual(saved["topic_record_counts"], {"geography": 1})
            self.assertNotIn("reference_answer", saved["results"][0])
            self.assertEqual(answer_key["records"][0]["reference_answer"], "भारत की राजधानी नई दिल्ली है।")
            self.assertEqual(saved["benchmark_sha256"], answer_key["benchmark_sha256"])
            self.assertEqual(len(saved["checkpoint_sha256"]), 64)
            self.assertEqual(saved["results"][0]["review_status"], "pending_human_model_output_review")
            self.assertTrue(saved["limitations"])

    def test_rejects_unapproved_benchmark(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {
                "vocab_size": 256, "block_size": 64, "n_embd": 8,
                "n_head": 2, "n_layer": 1, "dropout": 0.0,
            }
            model = ClusterLanguageModel(**config)
            checkpoint = root / "checkpoint.pt"
            torch.save({
                "model_config": config,
                "model_state_dict": model.state_dict(),
                "tokenizer": ByteTokenizer().to_dict(),
            }, checkpoint)
            benchmark = root / "benchmark.jsonl"
            benchmark.write_text(json.dumps(benchmark_record(status="pending"), ensure_ascii=False) + "\n", encoding="utf-8")
            args = Namespace(
                checkpoint=checkpoint, benchmark=benchmark, output=root / "review.json",
                max_new_tokens=2, temperature=1.0, top_k=8, seed=7, cpu=True,
            )
            with self.assertRaises(ValueError):
                run_evaluation(args)


if __name__ == "__main__":
    unittest.main()
