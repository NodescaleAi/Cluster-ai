"""Evaluate a Cluster AI checkpoint on a separate UTF-8 text file."""

import argparse
import json
from pathlib import Path

import torch

from cluster_ai.evaluation import evaluate_text
from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import ByteTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text-file", required=True, help="Held-out UTF-8 text; do not use training data.")
    parser.add_argument("--output", default="artifacts/evaluation.json")
    args = parser.parse_args()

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
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    tokenizer = ByteTokenizer.from_dict(checkpoint["tokenizer"])
    model = ClusterLanguageModel(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    metrics = evaluate_text(model, tokenizer, text)
    report = {
        "checkpoint": str(checkpoint_path),
        "evaluation_file": str(text_path),
        "model_parameters": checkpoint.get("parameter_count"),
        "training_step": checkpoint.get("step"),
        "device": str(device),
        **metrics,
        "note": "Perplexity is tokenizer- and dataset-dependent; compare only under matching evaluation conditions.",
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
