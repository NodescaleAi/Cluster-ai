"""Diagnostics for randomly initialized Cluster AI model instances."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn


def count_parameters(model: nn.Module, *, trainable_only: bool = False) -> int:
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module.")
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if not trainable_only or parameter.requires_grad
    )


def initialization_report(model: nn.Module) -> dict[str, Any]:
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module.")

    tensors = []
    total = 0
    finite = True
    for name, parameter in model.named_parameters():
        values = parameter.detach().to(dtype=torch.float64)
        is_finite = bool(torch.isfinite(values).all().item())
        finite = finite and is_finite
        item: dict[str, Any] = {
            "name": name,
            "shape": list(parameter.shape),
            "dtype": str(parameter.dtype),
            "numel": parameter.numel(),
            "requires_grad": parameter.requires_grad,
            "finite": is_finite,
        }
        if parameter.numel():
            item.update({
                "mean": float(values.mean().item()),
                "std": float(values.std(unbiased=False).item()),
                "min": float(values.min().item()),
                "max": float(values.max().item()),
            })
        tensors.append(item)
        total += parameter.numel()

    return {
        "schema_version": 1,
        "parameter_count": total,
        "trainable_parameter_count": count_parameters(model, trainable_only=True),
        "all_parameters_finite": finite,
        "parameter_tensors": tensors,
        "note": "Statistics describe initialization/current weights; they do not establish training quality.",
    }
