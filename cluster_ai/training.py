"""Small, independently testable training-step safeguards."""
from __future__ import annotations

import math
from collections.abc import Iterable

import torch


def clip_gradients(parameters: Iterable[torch.nn.Parameter], max_norm: float) -> float:
    """Clip gradients and return the pre-clipping global norm.

    Raises before optimizer.step when the configured limit or gradients are invalid.
    """
    if isinstance(max_norm, bool) or not isinstance(max_norm, (int, float)):
        raise ValueError("max_norm must be a finite positive number.")
    if not math.isfinite(float(max_norm)) or float(max_norm) <= 0:
        raise ValueError("max_norm must be a finite positive number.")
    params = [parameter for parameter in parameters if parameter.grad is not None]
    if not params:
        raise ValueError("Cannot clip gradients: no parameter has a gradient.")
    if any(not torch.isfinite(parameter.grad).all() for parameter in params):
        raise FloatingPointError("Non-finite gradient detected; optimizer step aborted.")
    norm = torch.nn.utils.clip_grad_norm_(params, float(max_norm), error_if_nonfinite=True)
    value = float(norm.detach().cpu().item())
    if not math.isfinite(value):
        raise FloatingPointError("Non-finite gradient norm detected; optimizer step aborted.")
    return value
