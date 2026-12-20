"""Evaluate a Cluster AI checkpoint on a separate UTF-8 text file."""

import argparse
import json
import platform
from pathlib import Path

import torch

from cluster_ai.checkpointing import load_checkpoint
from cluster_ai.evaluation import evaluate_text, sha256_file, sha256_json
from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import ByteTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text-file", required=True, help="Held-out UTF-8 text; do not use training data.")
    parser.add_argument("--output", default="artifacts/evaluation.json")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    checkpoint_path = Path(args.checkpoint)
    text_path = Path(args.text_file)
    if not checkpoint_path.is_file():
        parser.error(f"Checkpoint not found: {checkpoint_path}")
    if not text_path.is_file():
        parser.error(f"Evaluation text not found: {text_path}")

    text = text_path.read_text(encoding="utf-8")
    if not text.strip():
        parser.error("Evaluation text is empty.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    tokenizer = ByteTokenizer.from_dict(checkpoint["tokenizer"])
    model_config = checkpoint["model_config"]
    model = ClusterLanguageModel(**model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    metrics = evaluate_text(model, tokenizer, text, batch_size=args.batch_size)
    tokenizer_config = tokenizer.to_dict()
    report = {
        "evaluation_schema_version": 1,
        "checkpoint": str(checkpoint_path),
        "evaluation_file": str(text_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "evaluation_file_sha256": sha256_file(text_path),
        "model_config": model_config,
        "model_config_sha256": sha256_json(model_config),
        "tokenizer_sha256": sha256_json(tokenizer_config),
        "model_parameters": checkpoint.get("parameter_count"),
        "training_step": checkpoint.get("step"),
        "device": str(device),
        "runtime": {"python": platform.python_version(), "pytorch": torch.__version__},
        "evaluation_settings": {
            "method": "non_overlapping_next_token_windows",
            "batch_size": args.batch_size,
            "text_encoding": "UTF-8",
        },
        **metrics,
        "note": "Perplexity is tokenizer- and dataset-dependent; compare only matching checkpoint, held-out data, tokenizer, and evaluation settings. Hashes identify exact input bytes but do not establish data quality or independence.",
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
