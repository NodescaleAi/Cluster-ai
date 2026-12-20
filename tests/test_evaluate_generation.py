import unittest
from unittest.mock import patch

import torch

from cluster_ai.tokenizer import ByteTokenizer
from evaluate_generation import evaluate_records


class GenerationEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ByteTokenizer()
        self.records = [
            {
                "id": "en-001",
                "language": "en",
                "prompt": "What is gravity?",
                "reference_answer": "Gravity is an attraction between masses.",
                "rubric": ["Scientifically accurate"],
            },
            {
                "id": "hi-001",
                "language": "hi",
                "prompt": "गुरुत्वाकर्षण क्या है?",
                "reference_answer": "यह द्रव्यमान के बीच आकर्षण है।",
                "rubric": ["वैज्ञानिक रूप से सही"],
            },
        ]

    @patch("evaluate_generation.generate_reply", side_effect=["Gravity attracts masses.", "यह आकर्षण है।"])
    def test_generates_one_unscored_response_per_record(self, generate):
        outputs = evaluate_records(
            model=object(),
            tokenizer=self.tokenizer,
            records=self.records,
            device=torch.device("cpu"),
            seed=10,
        )
        self.assertEqual(len(outputs), 2)
        self.assertEqual([item["language"] for item in outputs], ["en", "hi"])
        self.assertEqual(outputs[0]["generated_response"], "Gravity attracts masses.")
        self.assertEqual(outputs[1]["generated_response"], "यह आकर्षण है।")
        self.assertTrue(all(item["human_review_status"] == "pending" for item in outputs))
        self.assertTrue(all("generation_diagnostics" in item for item in outputs))
        self.assertEqual(generate.call_count, 2)

    def test_rejects_invalid_generation_settings(self):
        with self.assertRaisesRegex(ValueError, "max_new_tokens"):
            evaluate_records(object(), self.tokenizer, self.records, torch.device("cpu"), max_new_tokens=0)
        with self.assertRaisesRegex(ValueError, "temperature"):
            evaluate_records(object(), self.tokenizer, self.records, torch.device("cpu"), temperature=0)

    @patch("evaluate_generation.generate_reply", return_value="")
    def test_empty_model_response_is_preserved_for_human_review(self, _generate):
        outputs = evaluate_records(
            object(), self.tokenizer, self.records[:1], torch.device("cpu")
        )
        self.assertEqual(outputs[0]["generated_response"], "")
        self.assertEqual(outputs[0]["generation_diagnostics"]["generated_token_count"], 0)
        self.assertEqual(outputs[0]["human_review_status"], "pending")


if __name__ == "__main__":
    unittest.main()
