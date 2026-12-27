"""Deterministic next-token evaluation and provenance helpers."""

import hashlib
import json
import math
from pathlib import Path

import torch

from cluster_ai.tokenizer import ByteTokenizer


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a file's exact bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value) -> str:
    """Hash JSON-compatible data using a stable canonical representation."""
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@torch.no_grad()
def evaluate_text(model, tokenizer: ByteTokenizer, text: str, batch_size: int = 16) -> dict:
    """Evaluate non-overlapping next-token windows from held-out text."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    token_ids = tokenizer.encode(text)
    block_size = model.block_size
    if len(token_ids) <= block_size:
        raise ValueError(
            f"Evaluation text must contain more than {block_size} UTF-8 bytes; "
            f"received {len(token_ids)}."
        )

    device = next(model.parameters()).device
    tokens = torch.tensor(token_ids, dtype=torch.long, device=device)
    total_loss = 0.0
    total_tokens = 0
    model_was_training = model.training
    model.eval()
    try:
        # Non-overlapping input windows; each target is counted exactly once.
        for start in range(0, len(tokens) - 1, block_size):
            end = min(start + block_size, len(tokens) - 1)
            inputs = tokens[start:end]
            targets = tokens[start + 1:end + 1]
            if len(inputs) == 0:
                continue
            _, loss = model(inputs.unsqueeze(0), targets.unsqueeze(0))
            count = targets.numel()
            total_loss += float(loss.item()) * count
            total_tokens += count
    finally:
        model.train(model_was_training)

    mean_loss = total_loss / total_tokens
    utf8_bytes = len(text.encode("utf-8"))
    unicode_characters = len(text)
    try:
        perplexity = math.exp(mean_loss)
    except OverflowError:
        perplexity = float("inf")
    return {
        "mean_loss": mean_loss,
        "perplexity": perplexity,
        "tokens_evaluated": total_tokens,
        "unicode_characters": unicode_characters,
        "utf8_bytes": utf8_bytes,
        "tokens_per_unicode_character": round(total_tokens / unicode_characters, 6) if unicode_characters else 0.0,
    }
