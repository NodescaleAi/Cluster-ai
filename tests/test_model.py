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

    def test_inference_runs_when_network_access_is_blocked(self):
        from unittest.mock import patch
        import socket

        prompt = torch.tensor([[1, 2]], dtype=torch.long)
        with patch.object(socket, "create_connection", side_effect=AssertionError("network used")), \
             patch.object(socket.socket, "connect", side_effect=AssertionError("network used")):
            output = self.model.generate(prompt, 2, top_k=1, do_sample=False)
        self.assertEqual(tuple(output.shape), (1, 4))

    def test_repeated_generation_keeps_model_parameter_state_bounded(self):
        prompt = torch.tensor([[7, 8, 9]], dtype=torch.long)
        parameter_shapes = [tuple(parameter.shape) for parameter in self.model.parameters()]
        for _ in range(24):
            output = self.model.generate(prompt, 2, top_k=1, do_sample=False)
            self.assertEqual(output.size(1), prompt.size(1) + 2)
        self.assertEqual(parameter_shapes, [tuple(parameter.shape) for parameter in self.model.parameters()])

    def test_greedy_generation_is_repeatable(self):
        prompt = torch.tensor([[10, 20, 30]], dtype=torch.long)
        first = self.model.generate(prompt, 6, do_sample=False)
        second = self.model.generate(prompt, 6, do_sample=False)
        self.assertTrue(torch.equal(first, second))

    def test_generation_resource_limits_reject_excessive_token_requests(self):
        with self.assertRaisesRegex(ValueError, "max_new_tokens"):
            self.model.generate(torch.tensor([[1]], dtype=torch.long), 4097)
        with self.assertRaisesRegex(ValueError, "batch size"):
            self.model.generate(torch.ones((17, 1), dtype=torch.long), 1)

    def test_generation_requires_boolean_sampling_mode(self):
        with self.assertRaisesRegex(ValueError, "do_sample"):
            self.model.generate(torch.tensor([[1]], dtype=torch.long), 1, do_sample=1)

    def test_generate_batch_returns_independent_prompt_sequences(self):
        prompts = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
        outputs = self.model.generate_batch(prompts, max_new_tokens=2, top_k=1)
        self.assertEqual(len(outputs), 2)
        self.assertTrue(torch.equal(outputs[0][:2], prompts[0]))
        self.assertTrue(torch.equal(outputs[1][:2], prompts[1]))
        self.assertEqual([output.numel() for output in outputs], [4, 4])

    def test_stream_generate_yields_incrementally_and_cancels(self):
        prompt = torch.tensor([[5, 6]], dtype=torch.long)
        stream = self.model.stream_generate(prompt, 4, top_k=1)
        first = next(stream)
        self.assertEqual(tuple(first.shape), (1, 1))
        stream.close()

        cancelled = list(self.model.stream_generate(
            prompt, 4, top_k=1, is_cancelled=lambda: True
        ))
        self.assertEqual(cancelled, [])

    def test_stream_generate_rejects_invalid_cancellation_callback(self):
        with self.assertRaisesRegex(ValueError, "callable"):
            list(self.model.stream_generate(
                torch.tensor([[1]], dtype=torch.long), 1, is_cancelled=True
            ))

    def test_generate_batch_rejects_invalid_prompt_shape(self):
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            self.model.generate_batch(torch.zeros(2, dtype=torch.long), 1)

    def test_generation_truncates_context_but_preserves_returned_prompt(self):
        prompt = torch.randint(0, 256, (1, self.model.block_size + 3))
        generated = self.model.generate(prompt, max_new_tokens=2, top_k=1)
        self.assertEqual(tuple(generated.shape), (1, prompt.size(1) + 2))
        self.assertTrue(torch.equal(generated[:, :prompt.size(1)], prompt))


    def test_attention_is_causal_for_every_batch_member(self):
        self.model.eval()
        tokens = torch.tensor(
            [[11, 12, 13, 14, 15, 16, 17, 18], [21, 22, 23, 24, 25, 26, 27, 28]],
            dtype=torch.long,
        )
        changed = tokens.clone()
        changed[0, 4:] = torch.tensor([101, 102, 103, 104])
        changed[1, 4:] = torch.tensor([111, 112, 113, 114])
        with torch.no_grad():
            original_logits, _ = self.model(tokens)
            changed_logits, _ = self.model(changed)
        self.assertTrue(torch.allclose(original_logits[:, :4], changed_logits[:, :4], atol=1e-6))

    def test_attention_handles_single_token_and_multiple_batches(self):
        from cluster_ai.model import CausalSelfAttention

        attention = CausalSelfAttention(n_embd=16, n_head=4, dropout=0.0)
        values = torch.randn(3, 1, 16, requires_grad=True)
        output = attention(values)
        self.assertEqual(tuple(output.shape), (3, 1, 16))
        self.assertTrue(torch.isfinite(output).all())
        output.sum().backward()
        self.assertTrue(torch.isfinite(values.grad).all())

    def test_forward_backward_remain_finite_for_supported_dropout_values(self):
        for dropout in (0.0, 0.1, 0.5, 1.0):
            with self.subTest(dropout=dropout):
                model = ClusterLanguageModel(
                    vocab_size=64, block_size=8, n_embd=16, n_head=4,
                    n_layer=2, dropout=dropout,
                )
                tokens = torch.randint(0, 64, (2, 8))
                _, loss = model(tokens, tokens)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(all(
                    parameter.grad is None or torch.isfinite(parameter.grad).all()
                    for parameter in model.parameters()
                ))

    def test_rejects_invalid_architecture_and_dropout(self):
        base = dict(vocab_size=256, block_size=8, n_embd=16, n_head=4, n_layer=2)
        for overrides in (
            {"n_head": 0},
            {"n_embd": 0},
            {"n_layer": 0},
            {"block_size": 0},
            {"vocab_size": 0},
            {"n_embd": 15},
            {"dropout": -0.1},
            {"dropout": 1.1},
            {"dropout": float("nan")},
            {"dropout": float("inf")},
            {"dropout": True},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    ClusterLanguageModel(**(base | overrides))


    def test_top_k_one_selects_the_highest_logit_deterministically(self):
        self.model.eval()
        prompt = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
        with torch.no_grad():
            logits, _ = self.model(prompt)
            expected = logits[:, -1, :].argmax(dim=-1)
        torch.manual_seed(1)
        generated = self.model.generate(prompt, 1, top_k=1, repetition_penalty=1.0)
        self.assertTrue(torch.equal(generated[:, -1], expected))

    def test_default_generation_does_not_penalize_repeated_byte_ids(self):
        from unittest.mock import patch

        prompt = torch.tensor([[2, 3]], dtype=torch.long)
        forced_logits = torch.full((1, 2, 256), -10.0)
        forced_logits[0, -1, 2] = 4.5
        forced_logits[0, -1, 3] = 4.4
        forced_logits[0, -1, 4] = 4.3
        with patch.object(self.model, "forward", return_value=(forced_logits, None)):
            generated = self.model.generate(prompt, 1, top_k=1)
        self.assertEqual(int(generated[0, -1]), 2)

    def test_repetition_penalty_changes_repeated_positive_logit_ranking(self):
        from unittest.mock import patch

        prompt = torch.tensor([[2, 3]], dtype=torch.long)
        forced_logits = torch.full((1, 2, 256), -10.0)
        forced_logits[0, -1, 2] = 5.0
        forced_logits[0, -1, 3] = 4.0
        forced_logits[0, -1, 4] = 3.0
        with patch.object(self.model, "forward", return_value=(forced_logits, None)):
            without_penalty = self.model.generate(
                prompt, 1, top_k=1, repetition_penalty=1.0
            )
        with patch.object(self.model, "forward", return_value=(forced_logits, None)):
            with_penalty = self.model.generate(
                prompt, 1, top_k=1, repetition_penalty=2.0
            )
        self.assertEqual(int(without_penalty[0, -1]), 2)
        self.assertEqual(int(with_penalty[0, -1]), 4)


    def test_stop_sequence_crosses_prompt_generation_boundary(self):
        from unittest.mock import patch

        prompt = torch.tensor([[7, 8]], dtype=torch.long)
        forced_logits = torch.full((1, 2, 256), -5.0)
        forced_logits[0, -1, 9] = 5.0
        with patch.object(self.model, "forward", return_value=(forced_logits, None)):
            generated = self.model.generate(
                prompt, 5, top_k=1, repetition_penalty=1.0,
                stop_sequences=[[8, 9]],
            )
        self.assertEqual(generated.tolist(), [[7, 8, 9]])

    def test_stop_sequence_spans_multiple_generated_tokens(self):
        from unittest.mock import patch

        prompt = torch.tensor([[1]], dtype=torch.long)
        outputs = []
        for token in (2, 3, 4):
            logits = torch.full((1, 1, 256), -10.0)
            logits[0, 0, token] = 10.0
            outputs.append((logits, None))

        with patch.object(self.model, "forward", side_effect=outputs):
            generated = self.model.generate(
                prompt, 8, top_k=1, repetition_penalty=1.0,
                stop_sequences=[[2, 3, 4]],
            )
        self.assertEqual(generated.tolist(), [[1, 2, 3, 4]])

    def test_generation_limit_is_respected_when_stop_is_absent(self):
        prompt = torch.tensor([[5, 6]], dtype=torch.long)
        generated = self.model.generate(
            prompt, 3, top_k=1, repetition_penalty=1.0,
            stop_sequences=[[255, 255]],
        )
        self.assertEqual(generated.size(1), prompt.size(1) + 3)

    def test_zero_generation_limit_returns_prompt_unchanged(self):
        prompt = torch.tensor([[5, 6]], dtype=torch.long)
        generated = self.model.generate(
            prompt, 0, stop_sequences=[[6, 0]],
        )
        self.assertTrue(torch.equal(generated, prompt))


if __name__ == "__main__":
    unittest.main()
