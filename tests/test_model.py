import unittest

import torch

from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import CharTokenizer


class TokenizerTests(unittest.TestCase):
    def test_round_trip(self):
        tokenizer = CharTokenizer("cluster ai")
        self.assertEqual(tokenizer.decode(tokenizer.encode("ai")), "ai")

    def test_unknown_character_is_rejected(self):
        tokenizer = CharTokenizer("abc")
        with self.assertRaises(ValueError):
            tokenizer.encode("z")


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.model = ClusterLanguageModel(
            vocab_size=16, block_size=8, n_embd=16, n_head=4, n_layer=2, dropout=0.0
        )

    def test_forward_shape_and_loss(self):
        tokens = torch.randint(0, 16, (2, 8))
        logits, loss = self.model(tokens, tokens)
        self.assertEqual(tuple(logits.shape), (2, 8, 16))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss))

    def test_generation_length(self):
        prompt = torch.zeros((1, 3), dtype=torch.long)
        generated = self.model.generate(prompt, max_new_tokens=2)
        self.assertEqual(tuple(generated.shape), (1, 5))


if __name__ == "__main__":
    unittest.main()
