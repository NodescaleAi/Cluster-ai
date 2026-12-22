"""Tests for assistant-only supervised fine-tuning data preparation."""
import unittest

import torch

from cluster_ai.conversation import END_MARKER, ROLE_MARKERS
from cluster_ai.sft_data import (
    IGNORE_INDEX,
    chunk_supervised_conversation,
    collate_supervised_batch,
    encode_supervised_conversation,
)
from cluster_ai.tokenizer import ByteTokenizer


class SupervisedDataTests(unittest.TestCase):
    def setUp(self):
        self.messages = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello there."},
            {"role": "user", "content": "How are you?"},
            {"role": "assistant", "content": "I am fine."},
        ]

    def test_only_assistant_content_and_end_marker_are_targets(self):
        inputs, targets = encode_supervised_conversation(self.messages)
        self.assertEqual(len(inputs), len(targets))
        supervised = [value for value in targets if value != IGNORE_INDEX]
        expected = ByteTokenizer().encode(
            "Hello there.\n" + END_MARKER + "I am fine.\n" + END_MARKER
        )
        self.assertEqual(supervised, expected)

    def test_user_content_and_role_prefixes_are_masked(self):
        inputs, targets = encode_supervised_conversation(self.messages)
        decoded = ByteTokenizer().decode(inputs)
        self.assertIn(ROLE_MARKERS["user"], decoded)
        self.assertIn(ROLE_MARKERS["assistant"], decoded)
        # The first assistant body starts after its role prefix and newline.
        first_reply_start = decoded.index(ROLE_MARKERS["assistant"]) + len(ROLE_MARKERS["assistant"]) + 1
        prefix_target_count = sum(value != IGNORE_INDEX for value in targets[:first_reply_start - 1])
        self.assertEqual(prefix_target_count, 0)

    def test_chunks_respect_block_size_and_keep_supervised_tokens(self):
        chunks = chunk_supervised_conversation(self.messages, block_size=24)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(inputs) <= 24 for inputs, _ in chunks))
        self.assertTrue(all(len(inputs) == len(targets) for inputs, targets in chunks))
        self.assertTrue(all(any(value != IGNORE_INDEX for value in targets) for _, targets in chunks))

    def test_collate_right_pads_and_masks_padding(self):
        examples = [([65, 66, 67], [66, 67, IGNORE_INDEX]), ([70], [71])]
        inputs, targets = collate_supervised_batch(examples, block_size=4)
        self.assertEqual(tuple(inputs.shape), (2, 4))
        self.assertEqual(tuple(targets.shape), (2, 4))
        self.assertEqual(inputs[1].tolist(), [70, 0, 0, 0])
        self.assertEqual(targets[1].tolist(), [71, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX])

    def test_collate_rejects_oversized_or_misaligned_examples(self):
        with self.assertRaises(ValueError):
            collate_supervised_batch([([1, 2], [2])], block_size=4)
        with self.assertRaises(ValueError):
            collate_supervised_batch([([1, 2, 3], [2, 3, 4])], block_size=2)

    def test_invalid_conversations_are_rejected(self):
        with self.assertRaises(ValueError):
            encode_supervised_conversation([{"role": "user", "content": "Hi"}])
        with self.assertRaises(ValueError):
            encode_supervised_conversation([{"role": "tool", "content": "Hi"}])

    def test_masked_targets_work_with_model_cross_entropy(self):
        from cluster_ai.model import ClusterLanguageModel

        inputs, targets = collate_supervised_batch(
            chunk_supervised_conversation(self.messages, block_size=32)[:2],
            block_size=32,
        )
        model = ClusterLanguageModel(
            vocab_size=256, block_size=32, n_embd=16, n_head=2, n_layer=1, dropout=0.0
        )
        _, loss = model(inputs, targets)
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss).item())


if __name__ == "__main__":
    unittest.main()
