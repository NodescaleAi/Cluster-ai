import unittest

from cluster_ai.generation_metrics import confidence_summary, generation_diagnostics


class GenerationDiagnosticsTests(unittest.TestCase):
    def test_empty_generation_has_zeroed_metrics(self):
        report = generation_diagnostics([])
        self.assertEqual(report["generated_token_count"], 0)
        self.assertEqual(report["unique_token_ratio"], 0.0)
        self.assertEqual(report["repeated_bigram_fraction"], 0.0)

    def test_repetition_is_reported_without_quality_claim(self):
        report = generation_diagnostics([1, 2, 1, 2, 1, 2])
        self.assertEqual(report["generated_token_count"], 6)
        self.assertGreater(report["repeated_bigram_fraction"], 0)
        self.assertGreater(report["repeated_trigram_fraction"], 0)
        self.assertEqual(
            report["interpretation"],
            "descriptive_only_not_a_semantic_quality_score",
        )

    def test_unique_sequence_has_no_repeated_ngrams(self):
        report = generation_diagnostics([1, 2, 3, 4, 5])
        self.assertEqual(report["unique_token_ratio"], 1.0)
        self.assertEqual(report["repeated_bigram_fraction"], 0.0)
        self.assertEqual(report["repeated_trigram_fraction"], 0.0)

    def test_hand_checked_ngram_metric_fixture(self):
        report = generation_diagnostics([1, 2, 1, 2])
        self.assertEqual(report["generated_token_count"], 4)
        self.assertEqual(report["unique_token_ratio"], 0.5)
        self.assertEqual(report["repeated_bigram_fraction"], 0.3333)
        self.assertEqual(report["repeated_trigram_fraction"], 0.0)

    def test_metric_fixture_uses_known_reference_values(self):
        report = generation_diagnostics([7, 7, 7])
        self.assertEqual(report["unique_token_ratio"], 0.3333)
        self.assertEqual(report["repeated_bigram_fraction"], 0.5)
        self.assertEqual(report["repeated_trigram_fraction"], 0.0)

    def test_wilson_interval_summarizes_human_binary_threshold(self):
        report = confidence_summary([5, 4, 2, 3])
        self.assertEqual(report["count"], 4)
        self.assertEqual(report["mean_score"], 3.5)
        self.assertEqual(report["score_at_least_4_fraction"], 0.5)
        self.assertLess(report["score_at_least_4_wilson_95_ci"][0], 0.5)
        self.assertGreater(report["score_at_least_4_wilson_95_ci"][1], 0.5)
        self.assertIn("not a model confidence", report["interval_note"])

    def test_rejects_invalid_token_ids(self):
        with self.assertRaises(ValueError):
            generation_diagnostics([1, -1])


if __name__ == "__main__":
    unittest.main()
