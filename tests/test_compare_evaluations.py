import unittest

from compare_evaluations import compare_reports


def report(checkpoint, loss=2.0, perplexity=7.389, **overrides):
    value = {
        "evaluation_schema_version": 1,
        "checkpoint_sha256": checkpoint * 64,
        "evaluation_file_sha256": "a" * 64,
        "tokenizer_sha256": "b" * 64,
        "evaluation_settings": {"method": "non_overlapping_next_token_windows", "batch_size": 16, "text_encoding": "UTF-8"},
        "tokens_evaluated": 120,
        "mean_loss": loss,
        "perplexity": perplexity,
        "device": "cpu",
        "runtime": {"python": "3.11", "pytorch": "2.x"},
    }
    value.update(overrides)
    return value


class EvaluationComparisonTests(unittest.TestCase):
    def test_compares_same_heldout_inputs_and_reports_delta(self):
        result = compare_reports(report("1", 2.0, 7.389), report("2", 1.5, 4.482))
        self.assertEqual(result["status"], "compared")
        self.assertEqual(result["outcome_by_mean_loss"], "candidate_lower_loss")
        self.assertAlmostEqual(result["delta_candidate_minus_baseline"]["mean_loss"], -0.5)
        self.assertAlmostEqual(result["relative_mean_loss_change_percent"], -25.0)
        self.assertTrue(result["limitations"])

    def test_rejects_different_evaluation_files(self):
        with self.assertRaisesRegex(ValueError, "evaluation_file_sha256 differs"):
            compare_reports(report("1"), report("2", evaluation_file_sha256="c" * 64))

    def test_rejects_different_tokenizers(self):
        with self.assertRaisesRegex(ValueError, "tokenizer_sha256 differs"):
            compare_reports(report("1"), report("2", tokenizer_sha256="c" * 64))

    def test_rejects_different_settings(self):
        with self.assertRaisesRegex(ValueError, "evaluation_settings differs"):
            compare_reports(report("1"), report("2", evaluation_settings={"batch_size": 8}))

    def test_rejects_same_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "same checkpoint"):
            compare_reports(report("1"), report("1"))

    def test_rejects_non_finite_metrics(self):
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            compare_reports(report("1", float("nan")), report("2"))

    def test_reports_runtime_and_device_differences(self):
        result = compare_reports(
            report("1"),
            report("2", device="cuda", runtime={"python": "3.12", "pytorch": "2.y"}),
        )
        self.assertEqual(len(result["warnings"]), 2)


if __name__ == "__main__":
    unittest.main()
