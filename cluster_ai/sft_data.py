"""Assistant-only next-byte supervision for reviewed native conversations.

This module only prepares masked examples. It does not approve data or train a model.
"""
from __future__ import annotations

from typing import Any, Iterable

import torch

from cluster_ai.conversation import END_MARKER, ROLE_MARKERS
from cluster_ai.tokenizer import ByteTokenizer


IGNORE_INDEX = -100


def encode_supervised_conversation(
    messages: Iterable[dict[str, Any]],
    tokenizer: ByteTokenizer | None = None,
) -> tuple[list[int], list[int]]:
    """Return aligned input IDs and next-token labels; non-assistant labels are masked."""
    tokenizer = tokenizer or ByteTokenizer()
    token_ids: list[int] = []
    supervised: list[bool] = []
    message_list = list(messages)
    if not message_list:
        raise ValueError("messages must not be empty")

    for index, message in enumerate(message_list):
        if not isinstance(message, dict):
            raise ValueError(f"messages[{index}] must be an object")
        role = message.get("role")
        content = message.get("content")
        if role not in ROLE_MARKERS:
            raise ValueError(f"messages[{index}].role is unsupported")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"messages[{index}].content must be a non-empty string")

        prefix_ids = tokenizer.encode(ROLE_MARKERS[role] + "\n")
        token_ids.extend(prefix_ids)
        supervised.extend([False] * len(prefix_ids))

        body = content.strip()
        if role == "assistant":
            body += "\n" + END_MARKER
        body_ids = tokenizer.encode(body)
        token_ids.extend(body_ids)
        supervised.extend([role == "assistant"] * len(body_ids))

        if index != len(message_list) - 1:
            separator_ids = tokenizer.encode("\n")
            token_ids.extend(separator_ids)
            supervised.extend([False] * len(separator_ids))

    # A token at position i is predicted from input position i-1.
    input_ids = token_ids[:-1]
    target_ids = [
        token_ids[index + 1] if supervised[index + 1] else IGNORE_INDEX
        for index in range(len(token_ids) - 1)
    ]
    if not any(label != IGNORE_INDEX for label in target_ids):
        raise ValueError("conversation contains no assistant target tokens")
    return input_ids, target_ids


def chunk_supervised_conversation(
    messages: Iterable[dict[str, Any]],
    block_size: int,
    tokenizer: ByteTokenizer | None = None,
) -> list[tuple[list[int], list[int]]]:
    """Split one encoded conversation into non-overlapping context windows."""
    if type(block_size) is not int or block_size < 2:
        raise ValueError("block_size must be an integer of at least 2")
    input_ids, target_ids = encode_supervised_conversation(messages, tokenizer)
    chunks = []
    for start in range(0, len(input_ids), block_size):
        inputs = input_ids[start:start + block_size]
        targets = target_ids[start:start + block_size]
        if not inputs or not any(label != IGNORE_INDEX for label in targets):
            continue
        chunks.append((inputs, targets))
    return chunks


def collate_supervised_batch(
    examples: list[tuple[list[int], list[int]]],
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad examples and mask padding so it contributes no loss."""
    if not examples:
        raise ValueError("examples must not be empty")
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    inputs = torch.zeros((len(examples), block_size), dtype=torch.long)
    targets = torch.full((len(examples), block_size), IGNORE_INDEX, dtype=torch.long)
    for row, pair in enumerate(examples):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"examples[{row}] must be an (input_ids, target_ids) tuple")
        input_ids, target_ids = pair
        if len(input_ids) != len(target_ids) or not input_ids:
            raise ValueError(f"examples[{row}] input and target lengths must match and be non-empty")
        if len(input_ids) > block_size:
            raise ValueError(f"examples[{row}] exceeds block_size")
        if any(type(token) is not int or not 0 <= token < 256 for token in input_ids):
            raise ValueError(f"examples[{row}] contains invalid input token IDs")
        if any(type(token) is not int or (token != IGNORE_INDEX and not 0 <= token < 256) for token in target_ids):
            raise ValueError(f"examples[{row}] contains invalid target token IDs")
        inputs[row, :len(input_ids)] = torch.tensor(input_ids, dtype=torch.long)
        targets[row, :len(target_ids)] = torch.tensor(target_ids, dtype=torch.long)
    return inputs, targets
