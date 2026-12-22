"""Run a small, explicitly non-authoritative prompt demo against an SFT checkpoint."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import torch

from chat import generate_reply
from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import ByteTokenizer


def load_prompts(path: Path) -> list[dict[str, str]]:
    prompts = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
        if not isinstance(record, dict) or not isinstance(record.get("id"), str):
            raise ValueError(f"Line {line_number} must contain a string id.")
        if record.get("language") not in {"en", "hi", "hinglish"}:
            raise ValueError(f"Line {line_number} has unsupported language.")
        if not isinstance(record.get("prompt"), str) or not record["prompt"].strip():
            raise ValueError(f"Line {line_number} has an empty prompt.")
        prompts.append(record)
    if not prompts:
        raise ValueError("No prompts found.")
    ids = [item["id"] for item in prompts]
    if len(ids) != len(set(ids)):
        raise ValueError("Prompt IDs must be unique.")
    return prompts


def repetition_ratio(text: str) -> float:
    words = text.lower().split()
    if len(words) < 2:
        return 0.0
    return 1.0 - (len(set(words)) / len(words))


def run_demo(checkpoint_path: Path, prompt_path: Path, output_path: Path,
             max_new_tokens: int = 96, temperature: float = 0.8,
             top_k: int = 40, seed: int = 42, cpu: bool = False) -> dict:
    if max_new_tokens < 1 or top_k < 1 or temperature <= 0:
        raise ValueError("Generation settings must be positive.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    tokenizer = ByteTokenizer.from_dict(checkpoint["tokenizer"])
    model = ClusterLanguageModel(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    model.to(device).eval()

    prompts = load_prompts(prompt_path)
    results = []
    for item in prompts:
        torch.manual_seed(seed)
        answer = generate_reply(
            model, tokenizer, [{"role": "user", "content": item["prompt"]}],
            device, max_new_tokens=max_new_tokens,
            temperature=temperature, top_k=top_k,
        )
        results.append({
            "id": item["id"],
            "language": item["language"],
            "prompt": item["prompt"],
            "answer": answer,
            "answer_characters": len(answer),
            "empty_answer": not bool(answer.strip()),
            "repetition_ratio": round(repetition_ratio(answer), 4),
        })

    report = {
        "schema_version": 1,
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": checkpoint.get("step"),
        "checkpoint_stage": (checkpoint.get("sft") or {}).get("stage")
            if isinstance(checkpoint.get("sft"), dict) else None,
        "device": str(device),
        "runtime": {"python": platform.python_version(), "pytorch": torch.__version__},
        "prompt_file": str(prompt_path),
        "prompt_count": len(results),
        "generation": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "repetition_penalty": 1.0,
            "seed": seed,
        },
        "automatic_checks": {
            "empty_answers": sum(item["empty_answer"] for item in results),
            "mean_answer_characters": round(
                sum(item["answer_characters"] for item in results) / len(results), 2
            ),
            "mean_repetition_ratio": round(
                sum(item["repetition_ratio"] for item in results) / len(results), 4
            ),
        },
        "results": results,
        "limitations": [
            "This is a smoke-test prompt set, not a statistically valid benchmark.",
            "Automatic checks do not measure correctness, helpfulness, safety, or language quality.",
            "Review every answer manually; do not use these prompts as training data.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompts", default="data/evaluation/demo_prompts_v1.jsonl")
    parser.add_argument("--output", default="artifacts/demo_evaluation.json")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    report = run_demo(
        Path(args.checkpoint), Path(args.prompts), Path(args.output),
        args.max_new_tokens, args.temperature, args.top_k, args.seed, args.cpu,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
