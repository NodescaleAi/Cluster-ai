"""Deterministic next-token evaluation for a trained Cluster AI checkpoint."""

import math

import torch

from cluster_ai.tokenizer import ByteTokenizer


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
            inputs = tokens[start:start + block_size]
            targets = tokens[start + 1:start + block_size + 1]
            if len(inputs) == 0 or len(targets) != len(inputs):
                continue
            # Batch dimension is explicit; this avoids padding and masked-token ambiguity.
            _, loss = model(inputs.unsqueeze(0), targets.unsqueeze(0))
            count = targets.numel()
            total_loss += float(loss.item()) * count
            total_tokens += count
    finally:
        model.train(model_was_training)

    mean_loss = total_loss / total_tokens
    try:
        perplexity = math.exp(mean_loss)
    except OverflowError:
        perplexity = float("inf")
    return {
        "mean_loss": mean_loss,
        "perplexity": perplexity,
        "tokens_evaluated": total_tokens,
    }
