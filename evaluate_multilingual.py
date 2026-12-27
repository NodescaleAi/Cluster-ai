"""Evaluate one checkpoint independently on each language's held-out UTF-8 text.

Expected directory layout:
  held_out/
    en.txt
    hi.txt
    ur.txt

Each file is evaluated separately. Keep these files disjoint from training data.
"""
import argparse
import json
from pathlib import Path

import torch

from cluster_ai.checkpointing import load_checkpoint

from cluster_ai.evaluation import evaluate_text
from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import ByteTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", default="artifacts/multilingual_evaluation.json")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    input_dir = Path(args.input_dir)
    if not checkpoint_path.is_file():
        parser.error(f"Checkpoint not found: {checkpoint_path}")
    if not input_dir.is_dir():
        parser.error(f"Evaluation directory not found: {input_dir}")

    files = sorted(input_dir.glob("*.txt"))
    if not files:
        parser.error(f"No language .txt files found in {input_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    tokenizer = ByteTokenizer.from_dict(checkpoint["tokenizer"])
    model = ClusterLanguageModel(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    languages = {}
    for path in files:
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            parser.error(f"Evaluation file is empty: {path}")
        try:
            metrics = evaluate_text(model, tokenizer, text)
        except ValueError as exc:
            parser.error(f"{path.name}: {exc}")
        languages[path.stem] = {
            "file": path.name,
            **metrics,
        }

    report = {
        "checkpoint": str(checkpoint_path),
        "training_step": checkpoint.get("step"),
        "model_parameters": checkpoint.get("parameter_count"),
        "device": str(device),
        "languages": languages,
        "note": (
            "Compare languages using the same tokenizer and held-out protocol. "
            "Byte-level perplexity is not directly comparable to subword-tokenizer perplexity."
        ),
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
