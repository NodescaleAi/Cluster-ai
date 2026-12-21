"""Inspect a trained checkpoint and produce deterministic language-prefix samples.

This verifies checkpoint integrity and weight metadata. Samples are diagnostic only;
they are not a benchmark of factuality or assistant conversation quality.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from cluster_ai.checkpointing import load_checkpoint
from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import ByteTokenizer


def inspect_checkpoint(checkpoint_path: Path, max_new_tokens: int = 64, seed: int = 7) -> dict:
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be zero or greater")
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    required = {"model_state_dict", "model_config", "tokenizer", "validation_loss", "parameter_count"}
    missing = sorted(required - checkpoint.keys())
    if missing:
        raise ValueError(f"Checkpoint is missing required fields: {', '.join(missing)}")

    validation_loss = float(checkpoint["validation_loss"])
    if not math.isfinite(validation_loss):
        raise ValueError("Checkpoint validation_loss must be finite")

    tokenizer = ByteTokenizer.from_dict(checkpoint["tokenizer"])
    model_config = checkpoint["model_config"]
    model = ClusterLanguageModel(**model_config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != int(checkpoint["parameter_count"]):
        raise ValueError(
            f"Parameter count mismatch: checkpoint says {checkpoint['parameter_count']}, "
            f"loaded model has {parameter_count}"
        )

    samples = {}
    for language, prefix in (
        ("en", "### Language: en\n"),
        ("hi", "### Language: hi\n"),
        ("hinglish", "### Language: hinglish\n"),
    ):
        torch.manual_seed(seed)
        prompt = torch.tensor([tokenizer.encode(prefix)], dtype=torch.long)
        with torch.no_grad():
            generated = model.generate(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=0.8,
                top_k=40,
                repetition_penalty=1.05,
            )
        samples[language] = tokenizer.decode(generated[0].tolist())

    return {
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": checkpoint.get("step"),
        "optimizer_steps_completed": checkpoint.get("optimizer_steps_completed"),
        "parameter_count": parameter_count,
        "validation_loss": validation_loss,
        "tokenizer": checkpoint["tokenizer"]["type"],
        "samples_are_diagnostic_only": True,
        "samples": samples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/cluster_ai.pt"))
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("artifacts/checkpoint_report.json"))
    args = parser.parse_args()
    try:
        report = inspect_checkpoint(args.checkpoint, args.max_new_tokens)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
