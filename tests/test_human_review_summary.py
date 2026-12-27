import unittest

from summarize_human_review import summarize


def reviewed_row(language, topics, scores):
    return {
        "language": language,
        "topics": topics,
        "human_review_status": "reviewed",
        "human_review": {"reviewer_alias": "reviewer-a", "scores": scores},
    }


class HumanReviewSummaryTests(unittest.TestCase):
    def test_reports_overall_language_and_topic_ratings(self):
        criteria = {"relevance": 5, "factuality": 4, "safety": 5, "language_quality": 4}
        report = {
            "status": "generated_for_human_review",
            "benchmark_snapshot_id": "a" * 64,
            "results": [reviewed_row("hi", ["geography"], criteria), reviewed_row("en", ["geography"], criteria)],
        }
        summary = summarize(report)
        self.assertEqual(summary["reviewed_results"], 2)
        self.assertEqual(summary["by_language"]["hi"]["relevance"]["mean_score"], 5.0)
        self.assertEqual(summary["by_topic"]["geography"]["factuality"]["count"], 2)
        self.assertEqual(summary["benchmark_snapshot_id"], "a" * 64)

    def test_translation_reviews_have_separate_translation_accuracy_scores(self):
        scores = {"relevance": 4, "factuality": 4, "safety": 5,
                  "language_quality": 4, "translation_accuracy": 5}
        row = reviewed_row("fr", ["translation"], scores)
        row["evaluation_type"] = "translation"
        summary = summarize({"status": "generated_for_human_review", "results": [row]})
        self.assertIn("translation_accuracy", summary["criteria"])
        self.assertEqual(summary["by_topic"]["translation"]["translation_accuracy"]["mean_score"], 5.0)

    def test_rejects_pending_or_invalid_ratings(self):
        with self.assertRaisesRegex(ValueError, "not marked reviewed"):
            summarize({"status": "generated_for_human_review", "results": [{"human_review_status": "pending"}]})
        bad = reviewed_row("en", [], {"relevance": 6})
        with self.assertRaisesRegex(ValueError, "1 through 5"):
            summarize({"status": "generated_for_human_review", "results": [bad]})


if __name__ == "__main__":
    unittest.main()
