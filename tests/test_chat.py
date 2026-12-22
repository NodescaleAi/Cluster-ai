import unittest

import torch

from chat import build_prompt, generate_reply
from cluster_ai.conversation import END_MARKER
from cluster_ai.tokenizer import ByteTokenizer


class FakeModel:
    block_size = 256

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.received_stop_sequences = None
        self.received_repetition_penalty = None

    def generate(self, context, **kwargs):
        self.received_stop_sequences = kwargs["stop_sequences"]
        self.received_repetition_penalty = kwargs["repetition_penalty"]
        continuation = self.tokenizer.encode("A generated reply.\n### User: next turn")
        return torch.tensor([context[0].tolist() + continuation], dtype=torch.long)


class ChatGenerationTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ByteTokenizer()
        self.messages = [{"role": "user", "content": "Hello"}]

    def test_build_prompt_uses_conversation_format(self):
        prompt = self.tokenizer.decode(build_prompt(self.messages, self.tokenizer, 256))
        self.assertIn("### User:\nHello", prompt)
        self.assertTrue(prompt.endswith("### Assistant:"))

    def test_generate_reply_uses_model_output_not_response_map(self):
        model = FakeModel(self.tokenizer)
        reply = generate_reply(model, self.tokenizer, self.messages, torch.device("cpu"))
        self.assertEqual(reply, "A generated reply.")
        self.assertEqual(
            model.received_stop_sequences,
            [
                self.tokenizer.encode("\n" + END_MARKER),
                self.tokenizer.encode("\n### User:"),
                self.tokenizer.encode("\n### System:"),
            ],
        )

    def test_chat_defaults_to_no_byte_level_repetition_penalty(self):
        model = FakeModel(self.tokenizer)
        generate_reply(model, self.tokenizer, self.messages, torch.device("cpu"))
        self.assertEqual(model.received_repetition_penalty, 1.0)

    def test_generation_stops_before_next_role_marker(self):
        model = FakeModel(self.tokenizer)
        reply = generate_reply(model, self.tokenizer, self.messages, torch.device("cpu"))
        self.assertNotIn("next turn", reply)

    def test_prompt_keeps_latest_message_when_history_is_too_long(self):
        history = [
            {"role": "user", "content": "old " * 30},
            {"role": "assistant", "content": "old answer " * 30},
            {"role": "user", "content": "latest question"},
        ]
        prompt = self.tokenizer.decode(build_prompt(history, self.tokenizer, 64))
        self.assertIn("latest question", prompt)

    def test_oversized_unicode_prompt_preserves_markers_and_token_limit(self):
        prompt_ids = build_prompt(
            [{"role": "user", "content": "🙂" * 100}],
            self.tokenizer,
            64,
        )
        prompt = self.tokenizer.decode(prompt_ids)
        self.assertLessEqual(len(prompt_ids), 64)
        self.assertTrue(prompt.startswith("### User:\n"))
        self.assertTrue(prompt.endswith("\n### Assistant:"))
        self.assertIn("🙂", prompt)

    def test_prompt_rejects_block_size_too_small_for_markers(self):
        with self.assertRaises(ValueError):
            build_prompt(self.messages, self.tokenizer, 5)

    def test_prompt_rejects_empty_history(self):
        with self.assertRaises(ValueError):
            build_prompt([], self.tokenizer, 64)


if __name__ == "__main__":
    unittest.main()
