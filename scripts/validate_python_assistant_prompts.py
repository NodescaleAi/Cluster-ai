"""Validate the evaluation-only Python assistant prompt set without loading a model."""
import argparse
import json
from pathlib import Path

EXPECTED = {"en", "hi", "hinglish"}


def validate(path):
    seen = set()
    prompts = set()
    counts = {language: 0 for language in EXPECTED}
    for line, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        record = json.loads(raw)
        if not isinstance(record, dict) or set(record) != {"id", "language", "prompt"}:
            raise ValueError(f"line {line}: expected id, language and prompt only")
        item, language, prompt = record["id"], record["language"], record["prompt"]
        if not isinstance(item, str) or not item.strip() or item in seen:
            raise ValueError(f"line {line}: invalid or duplicate id")
        if not isinstance(language, str) or language not in EXPECTED:
            raise ValueError(f"line {line}: unexpected language")
        if not isinstance(prompt, str) or not prompt.strip() or prompt.strip() in prompts:
            raise ValueError(f"line {line}: empty or duplicate prompt")
        seen.add(item)
        prompts.add(prompt.strip())
        counts[language] += 1
    if not all(counts.values()):
        raise ValueError("evaluation set must include every expected language")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/evaluation/python_assistant_prompts_v1.jsonl"))
    args = parser.parse_args()
    try:
        print(json.dumps(validate(args.input), sort_keys=True))
    except (OSError, UnicodeError, ValueError) as exc:
        parser.exit(1, f"Invalid evaluation prompts: {exc}\n")


if __name__ == "__main__":
    main()
