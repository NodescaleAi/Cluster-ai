"""Convert authorized JSONL chat records into Cluster AI's role-marked corpus.

Input line format:
{"messages":[{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi"}]}
"""
import argparse
import json
from pathlib import Path

from cluster_ai.conversation import format_messages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Source UTF-8 JSONL file")
    parser.add_argument("--output", default="data/conversations.txt")
    args = parser.parse_args()

    source = Path(args.input)
    destination = Path(args.output)
    if not source.is_file():
        parser.error(f"Input file does not exist: {source}")

    records = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            messages = record["messages"]
            if not isinstance(messages, list) or not messages:
                raise ValueError("'messages' must be a non-empty list")
            records.append(format_messages(messages))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            parser.error(f"Invalid JSONL record on line {line_number}: {exc}")

    if not records:
        parser.error("No conversation records found.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n\n".join(records) + "\n", encoding="utf-8")
    print(f"Prepared {len(records)} conversations: {destination}")


if __name__ == "__main__":
    main()
