import tempfile
import unittest
from pathlib import Path

import torch

from cluster_ai.evaluation import evaluate_text, sha256_file, sha256_json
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
        self.assertEqual(report["utf8_bytes"], len("Cluster AI evaluation text.".encode("utf-8")))
        self.assertEqual(report["unicode_characters"], len("Cluster AI evaluation text."))

    def test_short_text_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_text(self.model, self.tokenizer, "short")

    def test_evaluation_restores_training_mode(self):
        self.model.train()
        evaluate_text(self.model, self.tokenizer, "A sufficiently long evaluation sentence.")
        self.assertTrue(self.model.training)

    def test_rejects_nonpositive_batch_size(self):
        with self.assertRaisesRegex(ValueError, "batch_size"):
            evaluate_text(self.model, self.tokenizer, "A sufficiently long evaluation sentence.", batch_size=0)

    def test_file_hash_tracks_exact_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "heldout.txt"
            path.write_bytes(b"first version")
            first = sha256_file(path)
            path.write_bytes(b"second version")
            self.assertNotEqual(first, sha256_file(path))
            self.assertEqual(len(first), 64)

    def test_json_hash_is_key_order_independent(self):
        self.assertEqual(sha256_json({"a": 1, "b": 2}), sha256_json({"b": 2, "a": 1}))
        self.assertNotEqual(sha256_json({"a": 1}), sha256_json({"a": 2}))


if __name__ == "__main__":
    unittest.main()
