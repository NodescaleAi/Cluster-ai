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


    def test_unicode_round_trip_varied_scripts(self):
        samples = [
            "नमस्ते", "தமிழ்", "বাংলা", "ગુજરાતી", "ਪੰਜਾਬੀ",
            "العربية", "עברית", "日本語", "한국어", "ภาษาไทย",
            "हिंग्लिश mixed English 123 😀",
        ]
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(sample)), sample)

    def test_empty_and_long_text_round_trip(self):
        for sample in ("", "x" * 10000, "🌍" * 1000):
            with self.subTest(length=len(sample)):
                self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(sample)), sample)

    def test_rejects_non_integer_token_ids(self):
        with self.assertRaises(ValueError):
            self.tokenizer.decode([1, True])
        with self.assertRaises(ValueError):
            self.tokenizer.decode([1.5])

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


    def test_forward_rejects_invalid_input_contracts(self):
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            self.model(torch.zeros(8, dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "torch.long"):
            self.model(torch.zeros((1, 4), dtype=torch.int32))
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            self.model(torch.full((1, 4), 256, dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "same shape"):
            self.model(torch.zeros((1, 4), dtype=torch.long), torch.zeros((1, 3), dtype=torch.long))

    def test_loss_ignores_masked_targets(self):
        self.model.eval()
        tokens = torch.randint(0, 256, (2, 8))
        targets = tokens.clone()
        targets[:, -2:] = -100
        _, loss = self.model(tokens, targets)
        logits, _ = self.model(tokens)
        expected = torch.nn.functional.cross_entropy(
            logits[:, :-2, :].reshape(-1, 256),
            targets[:, :-2].reshape(-1),
        )
        self.assertTrue(torch.allclose(loss, expected))

    def test_all_masked_targets_return_finite_differentiable_zero(self):
        tokens = torch.randint(0, 256, (2, 8))
        targets = torch.full_like(tokens, -100)
        _, loss = self.model(tokens, targets)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(loss.item()), 0.0)
        loss.backward()
        self.assertIsNotNone(self.model.lm_head.weight.grad)

    def test_causal_attention_does_not_read_future_tokens(self):
        self.model.eval()
        first = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
        changed_future = first.clone()
        changed_future[:, 5:] = torch.tensor([90, 91, 92])
        with torch.no_grad():
            logits_a, _ = self.model(first)
            logits_b, _ = self.model(changed_future)
        self.assertTrue(torch.allclose(logits_a[:, :5], logits_b[:, :5], atol=1e-6))

    def test_generation_length(self):
        prompt = torch.zeros((1, 3), dtype=torch.long)
        generated = self.model.generate(prompt, max_new_tokens=2)
        self.assertEqual(tuple(generated.shape), (1, 5))

    def test_generation_with_top_k(self):
        prompt = torch.zeros((1, 3), dtype=torch.long)
        generated = self.model.generate(prompt, max_new_tokens=2, top_k=8)
        self.assertEqual(tuple(generated.shape), (1, 5))

    def test_generation_rejects_invalid_prompt_and_non_finite_options(self):
        with self.assertRaisesRegex(ValueError, "torch.long"):
            self.model.generate(torch.zeros((1, 2), dtype=torch.int32), 1)
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            self.model.generate(torch.full((1, 2), 256, dtype=torch.long), 1)
        with self.assertRaisesRegex(ValueError, "finite"):
            self.model.generate(torch.zeros((1, 2), dtype=torch.long), 1, temperature=float("nan"))
        with self.assertRaisesRegex(ValueError, "top_k"):
            self.model.generate(torch.zeros((1, 2), dtype=torch.long), 1, top_k=1.5)
        with self.assertRaisesRegex(ValueError, "token IDs"):
            self.model.generate(torch.zeros((1, 2), dtype=torch.long), 1, stop_sequences=[[256]])

    def test_stop_sequence_checks_each_batch_member(self):
        self.model.eval()
        prompt = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
        with torch.no_grad():
            logits, _ = self.model(prompt)
            expected_next = int(logits[1, -1].argmax().item())
        generated = self.model.generate(
            prompt, 3, stop_sequences=[[4, expected_next]], top_k=1
        )
        self.assertEqual(generated.size(0), 2)
        self.assertEqual(generated.size(1), 3)
        self.assertEqual(int(generated[1, -1].item()), expected_next)

    def test_generation_rejects_invalid_sampling_options(self):
        prompt = torch.zeros((1, 3), dtype=torch.long)
        with self.assertRaises(ValueError):
            self.model.generate(prompt, max_new_tokens=1, top_k=0)
        with self.assertRaises(ValueError):
            self.model.generate(prompt, max_new_tokens=1, repetition_penalty=0.5)
        with self.assertRaises(ValueError):
            self.model.generate(prompt, max_new_tokens=1, stop_sequences=[[]])


    def test_context_window_exact_boundary_and_overflow(self):
        at_limit = torch.randint(0, 256, (1, self.model.block_size))
        logits, loss = self.model(at_limit, at_limit)
        self.assertEqual(tuple(logits.shape), (1, self.model.block_size, 256))
        self.assertTrue(torch.isfinite(loss))

        over_limit = torch.randint(0, 256, (1, self.model.block_size + 1))
        with self.assertRaisesRegex(ValueError, "exceeds block_size"):
            self.model(over_limit)

    def test_generation_truncates_context_but_preserves_returned_prompt(self):
        prompt = torch.randint(0, 256, (1, self.model.block_size + 3))
        generated = self.model.generate(prompt, max_new_tokens=2, top_k=1)
        self.assertEqual(tuple(generated.shape), (1, prompt.size(1) + 2))
        self.assertTrue(torch.equal(generated[:, :prompt.size(1)], prompt))


if __name__ == "__main__":
    unittest.main()
