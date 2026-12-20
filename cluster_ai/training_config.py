"""Fail-fast validation for Cluster AI training configuration."""
from __future__ import annotations

import math
from typing import Any

REQUIRED = {
    "seed", "data_path", "output_dir", "train_split", "batch_size",
    "block_size", "max_steps", "eval_interval", "eval_batches",
    "learning_rate", "weight_decay", "grad_clip", "n_embd",
    "n_head", "n_layer", "dropout",
}


def validate_training_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate all training settings before touching data or output artifacts."""
    if not isinstance(config, dict):
        raise ValueError("Training config must be a JSON object.")
    missing = sorted(REQUIRED - config.keys())
    if missing:
        raise ValueError("Training config is missing required fields: " + ", ".join(missing))

    def number(name: str, *, minimum: float | None = None,
               maximum: float | None = None, exclusive_min: bool = False,
               exclusive_max: bool = False) -> float:
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number.")
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"{name} must be finite.")
        if minimum is not None and (result <= minimum if exclusive_min else result < minimum):
            relation = "greater than" if exclusive_min else "at least"
            raise ValueError(f"{name} must be {relation} {minimum}.")
        if maximum is not None and (result >= maximum if exclusive_max else result > maximum):
            relation = "less than" if exclusive_max else "at most"
            raise ValueError(f"{name} must be {relation} {maximum}.")
        return result

    def integer(name: str, *, minimum: int = 1) -> int:
        value = config[name]
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
        return value

    if type(config["seed"]) is not int:
        raise ValueError("seed must be an integer.")
    for name in ("data_path", "output_dir"):
        if not isinstance(config[name], str) or not config[name].strip():
            raise ValueError(f"{name} must be a non-empty path string.")

    split = number("train_split", minimum=0.0, maximum=1.0, exclusive_min=True)
    if split >= 1.0:
        raise ValueError("train_split must be greater than 0 and less than 1.")
    integer("batch_size")
    integer("block_size")
    integer("max_steps")
    integer("eval_interval")
    integer("eval_batches")
    n_embd = integer("n_embd")
    n_head = integer("n_head")
    integer("n_layer")
    if n_embd % n_head:
        raise ValueError("n_embd must be divisible by n_head.")
    number("learning_rate", minimum=0.0, exclusive_min=True)
    number("weight_decay", minimum=0.0)
    number("grad_clip", minimum=0.0, exclusive_min=True)
    number("dropout", minimum=0.0, maximum=1.0, exclusive_max=True)
    if "warmup_steps" in config:
        integer("warmup_steps", minimum=0)
    if "min_lr_ratio" in config:
        number("min_lr_ratio", minimum=0.0, maximum=1.0, exclusive_min=True)
    if "data_manifest_path" in config and (
        not isinstance(config["data_manifest_path"], str) or not config["data_manifest_path"].strip()
    ):
        raise ValueError("data_manifest_path must be a non-empty path string when provided.")
    return config
