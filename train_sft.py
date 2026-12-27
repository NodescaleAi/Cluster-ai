"""Assistant-token-masked supervised fine-tuning for Cluster AI's own checkpoint.

Prompt bytes are context only. Loss is computed only on assistant content and
its learned end marker. This script never downloads or loads a third-party model.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from cluster_ai.conversation import END_MARKER, ROLE_MARKERS
from cluster_ai.checkpointing import load_checkpoint
from cluster_ai.dataset_snapshot import capture_dataset
from cluster_ai.early_stopping import EarlyStopping
from cluster_ai.model import ClusterLanguageModel
from cluster_ai.resource_preflight import estimate_required_disk_bytes
from cluster_ai.run_events import RunEventLogger, classify_failure
from cluster_ai.tokenizer import ByteTokenizer
from cluster_ai.training import clip_gradients
from cluster_ai.training_state import TrainingState


def encode_record(record: dict, tokenizer: ByteTokenizer) -> tuple[list[int], list[bool]]:
    """Serialize one conversation and mark only assistant reply bytes as targets."""
    pieces: list[tuple[str, bool]] = []
    for message in record["messages"]:
        role = message["role"]
        content = message["content"].strip()
        pieces.append((ROLE_MARKERS[role] + "\n", False))
        pieces.append((content, role == "assistant"))
        if role == "assistant":
            pieces.append(("\n" + END_MARKER, True))
        pieces.append(("\n", False))
    text_parts: list[int] = []
    mask: list[bool] = []
    for text, is_target in pieces:
        encoded = tokenizer.encode(text)
        text_parts.extend(encoded)
        mask.extend([is_target] * len(encoded))
    return text_parts, mask


def make_windows(records: list[dict], tokenizer: ByteTokenizer, block_size: int):
    """Create overlapping-context windows while supervising every assistant byte once."""
    if block_size < 2:
        raise ValueError("block_size must be at least 2")
    stride = max(1, block_size // 2)
    windows = []
    for record_index, record in enumerate(records):
        tokens, target_mask = encode_record(record, tokenizer)
        if len(tokens) < 2:
            continue

        # Each window owns one non-overlapping target interval, but carries up
        # to block_size-stride preceding bytes as context. This prevents later
        # reply chunks from being trained as if they began a fresh conversation.
        for core_start in range(0, len(tokens) - 1, stride):
            core_end = min(core_start + stride, len(tokens) - 1)
            context_start = max(0, core_start - (block_size - stride))
            window_end = core_end + 1
            x = tokens[context_start:window_end - 1]
            labels = [
                tokens[position]
                if core_start < position <= core_end and target_mask[position]
                else -100
                for position in range(context_start + 1, window_end)
            ]
            if not any(label != -100 for label in labels):
                continue
            if len(x) > block_size:
                raise RuntimeError("Internal SFT window exceeded the model context size.")
            pad = block_size - len(x)
            if pad > 0:
                x.extend([0] * pad)
                labels.extend([-100] * pad)
            windows.append((x, labels, record_index))
    if not windows:
        raise ValueError("No assistant target tokens found in the supplied conversations.")
    return windows


def load_records_bytes(content: bytes, label: str) -> list[dict]:
    """Validate approved and rights-cleared data from captured snapshot bytes."""
    from audit_native_dataset import audit_file
    from validate_conversation_dataset import validate_record

    # The audit has a path-based interface. Audit a private temporary copy of
    # the captured bytes, then parse the same captured buffer below.
    with tempfile.TemporaryDirectory(prefix="cluster-ai-sft-audit-") as directory:
        audit_path = Path(directory) / "dataset.jsonl"
        audit_path.write_bytes(content)
        audit = audit_file(audit_path)
    if not audit["passed"] or not audit["training_ready"]:
        details = "; ".join(audit["errors"][:5])
        raise ValueError(
            f"SFT dataset {label} is not approved and rights-cleared for training. "
            + details
        )

    records = []
    seen = set()
    for line_number, raw in enumerate(content.decode("utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{label}:{line_number}: invalid JSON: {exc.msg}") from exc
        errors, digest = validate_record(record, require_approved=True)
        if errors:
            raise ValueError(f"{label}:{line_number}: " + "; ".join(errors))
        if digest in seen:
            raise ValueError(f"{label}:{line_number}: duplicate conversation")
        seen.add(digest)
        records.append(record)
    if not records:
        raise ValueError(f"No approved conversations found in {label}")
    return records


def load_records(path: Path) -> list[dict]:
    snapshot = capture_dataset(path)
    return load_records_bytes(snapshot.content, snapshot.path)


def ensure_disjoint_splits(train_records: list[dict], validation_records: list[dict]) -> None:
    """Reject conversation-level overlap between supervised train and validation."""
    from validate_conversation_dataset import validate_record

    train_hashes = set()
    for record in train_records:
        errors, digest = validate_record(record, require_approved=True)
        if errors or digest is None:
            raise ValueError("Training split contains a conversation that failed approval validation.")
        train_hashes.add(digest)

    for record in validation_records:
        errors, digest = validate_record(record, require_approved=True)
        if errors or digest is None:
            raise ValueError("Validation split contains a conversation that failed approval validation.")
        if digest in train_hashes:
            raise ValueError("conversation-level leakage: a conversation appears in both train and validation splits.")


def batch_from_windows(windows, indices, device):
    """Build a non-empty, shape-consistent batch from validated SFT windows."""
    if not isinstance(windows, (list, tuple)) or not windows:
        raise ValueError("windows must be a non-empty sequence.")
    if not isinstance(indices, (list, tuple)) or not indices:
        raise ValueError("batch indices must be a non-empty sequence.")
    selected = []
    expected_size = None
    for index in indices:
        if type(index) is not int or index < 0 or index >= len(windows):
            raise ValueError("batch index is outside the available windows.")
        window = windows[index]
        if not isinstance(window, (list, tuple)) or len(window) != 3:
            raise ValueError("each SFT window must contain inputs, labels, and a record index.")
        inputs, labels, record_index = window
        if not isinstance(inputs, (list, tuple)) or not isinstance(labels, (list, tuple)):
            raise ValueError("SFT window inputs and labels must be sequences.")
        if not inputs or len(inputs) != len(labels):
            raise ValueError("SFT window inputs and labels must have the same non-zero length.")
        if expected_size is None:
            expected_size = len(inputs)
        if len(inputs) != expected_size:
            raise ValueError("all SFT windows in a batch must have the same sequence length.")
        if any(type(token) is not int or token < 0 or token >= 256 for token in inputs):
            raise ValueError("SFT input contains an invalid byte-token ID.")
        if any(type(token) is not int or (token != -100 and not 0 <= token < 256) for token in labels):
            raise ValueError("SFT labels contain an invalid byte-token ID.")
        if not any(token != -100 for token in labels):
            raise ValueError("SFT window contains no assistant target tokens.")
        selected.append((inputs, labels))
    x = torch.tensor([item[0] for item in selected], dtype=torch.long, device=device)
    y = torch.tensor([item[1] for item in selected], dtype=torch.long, device=device)
    return x, y


@torch.no_grad()
def evaluate(model, windows, batch_size: int, device) -> tuple[float, int]:
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_targets = 0
    try:
        for start in range(0, len(windows), batch_size):
            indices = list(range(start, min(start + batch_size, len(windows))))
            x, y = batch_from_windows(windows, indices, device)
            logits, _ = model(x)
            count = int((y != -100).sum().item())
            if count == 0:
                continue
            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                ignore_index=-100, reduction="sum",
            )
            total_loss += float(loss_sum.item())
            total_targets += count
    finally:
        model.train(was_training)
    if total_targets == 0:
        raise ValueError("Validation split contains no assistant target tokens.")
    return total_loss / total_targets, total_targets


def validate_sft_config(config: dict) -> dict:
    """Validate SFT optimizer and run settings before loading data or writing artifacts."""
    if not isinstance(config, dict):
        raise ValueError("SFT config must be a JSON object.")
    for name in ("batch_size", "max_steps", "eval_interval"):
        value = config.get(name)
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    for name, minimum, exclusive in (
        ("learning_rate", 0.0, True),
        ("weight_decay", 0.0, False),
        ("grad_clip", 0.0, True),
    ):
        value = config.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a finite number.")
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite number.")
        invalid = value <= minimum if exclusive else value < minimum
        if invalid:
            relation = "greater than" if exclusive else "at least"
            raise ValueError(f"{name} must be {relation} {minimum}.")
    patience = config.get("early_stopping_patience")
    if patience is not None and (type(patience) is not int or patience < 1):
        raise ValueError("early_stopping_patience must be a positive integer.")
    if "early_stopping_min_delta" in config:
        delta = config["early_stopping_min_delta"]
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(float(delta)) or delta < 0:
            raise ValueError("early_stopping_min_delta must be a finite non-negative number.")
        if patience is None:
            raise ValueError("early_stopping_min_delta requires early_stopping_patience.")
    return config


def run_training(args) -> dict:
    config = validate_sft_config(json.loads(args.config.read_text(encoding="utf-8")))
    if args.max_steps is not None and (type(args.max_steps) is not int or args.max_steps < 1):
        raise ValueError("--max-steps must be a positive integer when provided.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    checkpoint = load_checkpoint(args.init_checkpoint, map_location="cpu")
    model_config = checkpoint["model_config"]
    tokenizer = ByteTokenizer.from_dict(checkpoint["tokenizer"])
    if model_config["vocab_size"] != tokenizer.vocab_size:
        raise ValueError("Checkpoint tokenizer vocabulary does not match model configuration.")
    model = ClusterLanguageModel(**model_config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)

    train_snapshot = capture_dataset(args.train)
    validation_snapshot = capture_dataset(args.validation)
    train_records = load_records_bytes(train_snapshot.content, train_snapshot.path)
    validation_records = load_records_bytes(validation_snapshot.content, validation_snapshot.path)
    ensure_disjoint_splits(train_records, validation_records)
    train_windows = make_windows(train_records, tokenizer, int(model_config["block_size"]))
    validation_windows = make_windows(validation_records, tokenizer, int(model_config["block_size"]))

    batch_size = config["batch_size"]
    steps = args.max_steps if args.max_steps is not None else config["max_steps"]
    learning_rate = float(config["learning_rate"])
    weight_decay = float(config["weight_decay"])
    grad_clip = float(config["grad_clip"])
    eval_interval = config["eval_interval"]

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    estimated_disk_bytes = estimate_required_disk_bytes(
        parameter_count, train_snapshot.byte_count + validation_snapshot.byte_count
    )
    available_disk_bytes = shutil.disk_usage(output).free
    if available_disk_bytes < estimated_disk_bytes:
        raise OSError(
            f"Insufficient free disk space: need approximately {estimated_disk_bytes} bytes, "
            f"have {available_disk_bytes} bytes."
        )
    event_logger = RunEventLogger(output / "sft_run_events.jsonl")
    event_logger.emit("run_started", step=0, details={
        "train_sha256": train_snapshot.sha256,
        "validation_sha256": validation_snapshot.sha256,
        "device": str(device),
        "estimated_disk_bytes": estimated_disk_bytes,
    })
    metrics_path = output / "sft_metrics.csv"
    metrics_tmp_path = output / "sft_metrics.csv.tmp"
    best_validation = math.inf
    final_train_loss = math.nan
    completed_steps = 0
    stop_reason = "max_steps_reached"
    early_stopper = (
        EarlyStopping(config["early_stopping_patience"], config.get("early_stopping_min_delta", 0.0))
        if "early_stopping_patience" in config else None
    )
    run_state = TrainingState()
    run_state.transition("training")

    with metrics_tmp_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["step", "train_loss", "validation_loss", "validation_target_tokens"])
        writer.writeheader()
        for step in range(steps):
            indices = [random.randrange(len(train_windows)) for _ in range(batch_size)]
            x, y = batch_from_windows(train_windows, indices, device)
            model.train()
            _, loss = model(x, y)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("Non-finite supervised training loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip_gradients(model.parameters(), grad_clip)
            optimizer.step()
            completed_steps = step + 1
            final_train_loss = float(loss.item())

            if step % eval_interval == 0 or step == steps - 1:
                run_state.transition("validating")
                event_logger.emit("validation_started", step=step)
                try:
                    val_loss, target_tokens = evaluate(model, validation_windows, batch_size, device)
                except Exception as exc:
                    run_state.transition("failed")
                    event_logger.emit("run_failed", step=step, details={
                        "failure_class": classify_failure(exc), "error_type": type(exc).__name__
                    })
                    raise
                event_logger.emit("validation_completed", step=step, details={
                    "validation_loss": val_loss, "validation_target_tokens": target_tokens
                })
                run_state.transition("training")
                writer.writerow({
                    "step": step, "train_loss": final_train_loss,
                    "validation_loss": val_loss, "validation_target_tokens": target_tokens,
                })
                stream.flush()
                os.fsync(stream.fileno())
                print(f"step {step + 1}/{steps} train_loss={final_train_loss:.4f} validation_loss={val_loss:.4f} targets={target_tokens}")
                if val_loss < best_validation:
                    best_validation = val_loss
                    saved = dict(checkpoint)
                    saved.update({
                        "model_state_dict": model.state_dict(),
                        "validation_loss": val_loss,
                        "sft": {
                            "stage": "assistant_token_masked_supervised_finetuning",
                            "optimizer_steps_completed": step + 1,
                            "train_conversations": len(train_records),
                            "validation_conversations": len(validation_records),
                            "train_windows": len(train_windows),
                            "validation_windows": len(validation_windows),
                            "validation_target_tokens": target_tokens,
                            "base_checkpoint": str(args.init_checkpoint),
                            "training_config": config,
                            "dataset_snapshots": {
                                "train_sha256": train_snapshot.sha256,
                                "train_bytes": train_snapshot.byte_count,
                                "validation_sha256": validation_snapshot.sha256,
                                "validation_bytes": validation_snapshot.byte_count,
                            },
                        },
                    })
                    temporary = output / "cluster_ai_sft_best.tmp.pt"
                    torch.save(saved, temporary)
                    temporary.replace(output / "cluster_ai_sft_best.pt")
                    event_logger.emit("checkpoint_saved", step=step + 1, details={"selection": "best"})
                if early_stopper is not None and early_stopper.update(val_loss):
                    stop_reason = "early_stopping_patience_exhausted"
                    break

    metrics_tmp_path.replace(metrics_path)
    run_state.transition("completed")
    final = dict(checkpoint)
    final.update({
        "model_state_dict": model.state_dict(),
        "validation_loss": best_validation,
        "sft": {
            "stage": "assistant_token_masked_supervised_finetuning",
            "optimizer_steps_completed": completed_steps,
            "final_train_loss": final_train_loss,
            "best_validation_loss": best_validation,
            "stop_reason": stop_reason,
            "train_conversations": len(train_records),
            "validation_conversations": len(validation_records),
            "train_windows": len(train_windows),
            "validation_windows": len(validation_windows),
            "base_checkpoint": str(args.init_checkpoint),
            "training_config": config,
            "dataset_snapshots": {
                "train_sha256": train_snapshot.sha256,
                "train_bytes": train_snapshot.byte_count,
                "validation_sha256": validation_snapshot.sha256,
                "validation_bytes": validation_snapshot.byte_count,
            },
        },
    })
    temporary = output / "cluster_ai_sft.tmp.pt"
    torch.save(final, temporary)
    temporary.replace(output / "cluster_ai_sft.pt")
    report = {
        "status": "training_completed",
        "base_checkpoint": str(args.init_checkpoint),
        "optimizer_steps_completed": completed_steps,
        "stop_reason": stop_reason,
        "run_state": run_state.current,
        "run_state_history": run_state.history,
        "train_conversations": len(train_records),
        "validation_conversations": len(validation_records),
        "dataset_snapshots": {
            "train_sha256": train_snapshot.sha256,
            "train_bytes": train_snapshot.byte_count,
            "validation_sha256": validation_snapshot.sha256,
            "validation_bytes": validation_snapshot.byte_count,
        },
        "train_windows": len(train_windows),
        "validation_windows": len(validation_windows),
        "final_train_loss": final_train_loss,
        "best_validation_loss": best_validation,
        "checkpoint": str(output / "cluster_ai_sft.pt"),
        "best_checkpoint": str(output / "cluster_ai_sft_best.pt"),
        "metrics": str(metrics_path),
        "note": "This reports optimization metrics only; it does not establish useful assistant quality.",
    }
    event_logger.emit("run_completed", step=completed_steps, details={
        "best_validation_loss": best_validation, "stop_reason": stop_reason
    })
    (output / "sft_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/sft_cpu.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/sft"))
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    for path in (args.init_checkpoint, args.train, args.validation, args.config):
        if not path.is_file():
            parser.error(f"Required file does not exist: {path}")
    try:
        report = run_training(args)
    except (OSError, UnicodeError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
