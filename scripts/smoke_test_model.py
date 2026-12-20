"""Run a tiny forward/backward/generation smoke test for Cluster AI.

This verifies model execution only. It does not train on or approve any dataset.
"""
from __future__ import annotations

import math

import torch

from cluster_ai.model import ClusterLanguageModel


def main() -> None:
    torch.manual_seed(42)
    model = ClusterLanguageModel(
        vocab_size=256,
        block_size=16,
        n_embd=32,
        n_head=4,
        n_layer=1,
        dropout=0.0,
    )
    tokens = torch.randint(0, 256, (2, 8), dtype=torch.long)

    logits, loss = model(tokens, tokens)
    assert tuple(logits.shape) == (2, 8, 256), tuple(logits.shape)
    assert loss is not None and math.isfinite(float(loss.detach()))

    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients, "No gradients were produced."
    assert all(torch.isfinite(grad).all().item() for grad in gradients)

    generated = model.generate(tokens[:1, :4], max_new_tokens=2, top_k=10)
    assert tuple(generated.shape) == (1, 6), tuple(generated.shape)

    print("MODEL_SMOKE_TEST=PASS")
    print(f"LOGITS_SHAPE={tuple(logits.shape)}")
    print(f"LOSS={float(loss.detach()):.6f}")
    print("BACKWARD_PASS=PASS")
    print("GENERATION_SHAPE=PASS")
    print("NOTE=Smoke test only; no dataset training was performed.")


if __name__ == "__main__":
    main()
