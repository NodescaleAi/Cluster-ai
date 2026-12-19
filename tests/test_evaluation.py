import unittest

import torch

from cluster_ai.evaluation import evaluate_text
from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import ByteTokenizer


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ByteTokenizer()
        self.model = ClusterLanguageModel(
            vocab_size=256, block_size=8, n_embd=16, n_head=4, n_layer=1, dropout=0.0
        )

    def test_evaluation_returns_finite_metrics(self):
        report = evaluate_text(self.model, self.tokenizer, "Cluster AI evaluation text.")
        self.assertEqual(report["tokens_evaluated"], len("Cluster AI evaluation text.".encode("utf-8")) - 1)
        self.assertTrue(torch.isfinite(torch.tensor(report["mean_loss"])))
        self.assertGreater(report["perplexity"], 0)

    def test_short_text_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_text(self.model, self.tokenizer, "short")

    def test_evaluation_restores_training_mode(self):
        self.model.train()
        evaluate_text(self.model, self.tokenizer, "A sufficiently long evaluation sentence.")
        self.assertTrue(self.model.training)


if __name__ == "__main__":
    unittest.main()
