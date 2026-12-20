"""Import the reviewed OpenAssistant OASST1 conversation export into private JSONL.

The importer downloads only the upstream ready-for-export message file. It filters
records using upstream review/deletion/synthetic and safety labels, reconstructs
root-to-leaf dialogue paths, and marks every output pending local human review.
It never downloads a pretrained model and never commits dataset bytes to Git.
"""
from __future__ import annotations

import argparse
import gzip
import json
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Iterable

DATASET_ID = "OpenAssistant/oasst1"
DATASET_URL = (
    "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/"
    "2023-04-12_oasst_ready.messages.jsonl.gz"
)
LICENSE = "Apache-2.0"
BLOCKED_LABELS = (
    "spam", "lang_mismatch", "pii", "not_appropriate",
    "hate_speech", "sexual_content", "violence",
)


def _label_value(labels: dict, name: str):
    value = labels.get(name)
    if isinstance(value, dict):
        return value.get("value")
    return None


def _eligible(message: dict, min_review_count: int) -> bool:
    if message.get("deleted") is not False:
        return False
    if message.get("review_result") is not True:
        return False
    if message.get("synthetic") is not False:
        return False
    if int(message.get("review_count") or 0) < min_review_count:
        return False
    if not isinstance(message.get("text"), str) or not message["text"].strip():
        return False
    if message.get("role") not in {"prompter", "assistant"}:
        return False
    labels = message.get("labels")
    if not isinstance(labels, dict):
        return False
    for name in BLOCKED_LABELS:
        score = _label_value(labels, name)
        if not isinstance(score, (int, float)) or score != 0:
            return False
    return True


def convert_messages(rows: Iterable[dict], *, min_review_count: int = 2,
                     max_conversations: int = 0) -> tuple[list[dict], dict]:
    trees: dict[str, dict[str, dict]] = defaultdict(dict)
    rejected = 0
    total = 0
    for row in rows:
        total += 1
        tree_id = row.get("message_tree_id")
        message_id = row.get("message_id")
        if not isinstance(tree_id, str) or not isinstance(message_id, str):
            rejected += 1
            continue
        if not _eligible(row, min_review_count):
            rejected += 1
            continue
        trees[tree_id][message_id] = row

    conversations = []
    for tree_id in sorted(trees):
        nodes = trees[tree_id]
        children: dict[str | None, list[dict]] = defaultdict(list)
        for node in nodes.values():
            parent_id = node.get("parent_id")
            if parent_id is not None and parent_id not in nodes:
                continue
            children[parent_id].append(node)

        def walk(node: dict, path: list[dict]):
            current = path + [node]
            next_nodes = children.get(node["message_id"], [])
            if not next_nodes:
                if len(current) < 2 or current[-1].get("role") != "assistant":
                    return
                languages = {item.get("lang") for item in current}
                if len(languages) != 1 or None in languages:
                    return
                messages = [
                    {
                        "role": "user" if item["role"] == "prompter" else "assistant",
                        "content": item["text"].strip(),
                    }
                    for item in current
                ]
                if any(messages[i]["role"] == messages[i - 1]["role"]
                       for i in range(1, len(messages))):
                    return
                conversations.append({
                    "metadata": {
                        "dataset_id": "oasst1-ready-2023-04-12",
                        "source": "OpenAssistant OASST1 ready-for-export messages",
                        "license": LICENSE,
                        "permission_basis": "license_permits_training",
                        "review_status": "pending_human_review",
                        "language": next(iter(languages)),
                        "upstream_dataset": DATASET_ID,
                        "upstream_tree_id": tree_id,
                        "upstream_message_ids": [item["message_id"] for item in current],
                    },
                    "messages": messages,
                })
                return
            # Retain every clean branch; a later split operates on whole conversations.
            for child in sorted(next_nodes, key=lambda item: (item.get("rank", 999), item["message_id"])):
                walk(child, current)

        for root in sorted(children.get(None, []), key=lambda item: item["message_id"]):
            if root.get("role") == "prompter":
                walk(root, [])

    # Stable cap for reproducible small imports.
    conversations.sort(key=lambda item: (
        item["metadata"]["upstream_tree_id"],
        item["metadata"]["upstream_message_ids"],
    ))
    if max_conversations > 0:
        conversations = conversations[:max_conversations]
    stats = {
        "source_messages_seen": total,
        "source_messages_rejected": rejected,
        "eligible_trees": len(trees),
        "conversations_emitted": len(conversations),
        "review_status": "pending_human_review",
        "note": "Upstream automated/community review is not a substitute for local human approval.",
    }
    return conversations, stats


def read_gzip_jsonl(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at source line {line_number}: {exc.msg}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-file", type=Path, help="Use an existing OASST1 .jsonl.gz export.")
    parser.add_argument("--output", type=Path, default=Path("data/private/oasst1_pending.jsonl"))
    parser.add_argument("--max-conversations", type=int, default=0,
                        help="Optional deterministic cap; 0 imports every eligible path.")
    parser.add_argument("--min-review-count", type=int, default=2)
    args = parser.parse_args()
    if args.max_conversations < 0 or args.min_review_count < 1:
        parser.error("max-conversations must be >= 0 and min-review-count must be >= 1")

    source = args.source_file
    if source is None:
        source = Path("data/raw/oasst1/2023-04-12_oasst_ready.messages.jsonl.gz")
        source.parent.mkdir(parents=True, exist_ok=True)
        if not source.exists():
            print(f"Downloading {DATASET_ID} ready-for-export messages...")
            urllib.request.urlretrieve(DATASET_URL, source)

    try:
        records, stats = convert_messages(
            read_gzip_jsonl(source),
            min_review_count=args.min_review_count,
            max_conversations=args.max_conversations,
        )
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    if not records:
        parser.error("No eligible conversations found; inspect the source release and filter report.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    report_path = args.output.with_suffix(".import_report.json")
    report_path.write_text(json.dumps({
        "dataset": DATASET_ID,
        "source_url": DATASET_URL,
        "license": LICENSE,
        "output": str(args.output),
        **stats,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"Pending-review dataset: {args.output}")
    print(f"Import report: {report_path}")


if __name__ == "__main__":
    main()
