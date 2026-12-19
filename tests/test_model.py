import unittest

import torch

from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import ByteTokenizer


class TokenizerTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ByteTokenizer()

    def test_ascii_round_trip(self):
        text = "Cluster AI"
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)

    def test_multilingual_round_trip(self):
        text = "Cluster AI — नमस्ते — مرحباً — こんにちは"
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)

    def test_fixed_vocabulary(self):
        self.assertEqual(self.tokenizer.vocab_size, 256)

    def test_checkpoint_config_round_trip(self):
        restored = ByteTokenizer.from_dict(self.tokenizer.to_dict())
        self.assertEqual(restored.decode(restored.encode("AI")), "AI")

    def test_invalid_token_is_rejected(self):
        with self.assertRaises(ValueError):
            self.tokenizer.decode([256])


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.model = ClusterLanguageModel(
            vocab_size=256, block_size=8, n_embd=16, n_head=4, n_layer=2, dropout=0.0
        )

    def test_forward_shape_and_loss(self):
        tokens = torch.randint(0, 256, (2, 8))
        logits, loss = self.model(tokens, tokens)
        self.assertEqual(tuple(logits.shape), (2, 8, 256))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss))

    def test_generation_length(self):
        prompt = torch.zeros((1, 3), dtype=torch.long)
        generated = self.model.generate(prompt, max_new_tokens=2)
        self.assertEqual(tuple(generated.shape), (1, 5))

    def test_generation_with_top_k(self):
        prompt = torch.zeros((1, 3), dtype=torch.long)
        generated = self.model.generate(prompt, max_new_tokens=2, top_k=8)
        self.assertEqual(tuple(generated.shape), (1, 5))

    def test_generation_rejects_invalid_sampling_options(self):
        prompt = torch.zeros((1, 3), dtype=torch.long)
        with self.assertRaises(ValueError):
            self.model.generate(prompt, max_new_tokens=1, top_k=0)
        with self.assertRaises(ValueError):
            self.model.generate(prompt, max_new_tokens=1, repetition_penalty=0.5)
        with self.assertRaises(ValueError):
            self.model.generate(prompt, max_new_tokens=1, stop_sequences=[[]])


if __name__ == "__main__":
    unittest.main()
