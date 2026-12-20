"""Deterministic learning-rate schedule helpers."""
from __future__ import annotations

import math


def cosine_warmup_learning_rate(
    step: int,
    *,
    total_steps: int,
    base_learning_rate: float,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.1,
) -> float:
    """Return the learning rate for a zero-based optimizer step.

    Warmup increases linearly from base_lr / warmup_steps to base_lr.
    Cosine decay then approaches min_lr_ratio * base_lr at the final step.
    """
    if type(step) is not int or step < 0:
        raise ValueError("step must be a non-negative integer.")
    if type(total_steps) is not int or total_steps < 1:
        raise ValueError("total_steps must be a positive integer.")
    if type(warmup_steps) is not int or warmup_steps < 0:
        raise ValueError("warmup_steps must be a non-negative integer.")
    if warmup_steps > total_steps:
        raise ValueError("warmup_steps cannot exceed total_steps.")
    for name, value in (
        ("base_learning_rate", base_learning_rate),
        ("min_lr_ratio", min_lr_ratio),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    if base_learning_rate <= 0:
        raise ValueError("base_learning_rate must be greater than zero.")
    if not 0 < min_lr_ratio <= 1:
        raise ValueError("min_lr_ratio must be greater than zero and at most one.")
    if step >= total_steps:
        return float(base_learning_rate) * float(min_lr_ratio)
    if warmup_steps and step < warmup_steps:
        return float(base_learning_rate) * (step + 1) / warmup_steps
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(base_learning_rate) * (
        float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine
    )
