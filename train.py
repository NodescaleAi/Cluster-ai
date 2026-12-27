"""Train Cluster AI from random initialization with validation and experiment logs."""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import random
import shutil
from pathlib import Path

import torch

from cluster_ai.checkpointing import (
    atomic_json_save, atomic_torch_save, capture_rng_state, checkpoint_metadata,
    restore_rng_state, sha256_file, stable_json_sha256, validate_resume_payload,
)
from cluster_ai.dataset_snapshot import capture_dataset
from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import ByteTokenizer
from cluster_ai.training_config import validate_training_config
from cluster_ai.training import clip_gradients
from cluster_ai.schedule import cosine_warmup_learning_rate
from cluster_ai.resource_preflight import estimate_required_disk_bytes
from cluster_ai.run_events import RunEventLogger, classify_failure


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def make_eval_batches(
    source: torch.Tensor,
    block_size: int,
    batch_size: int,
    num_batches: int,
    seed: int,
    device: torch.device,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Create fixed validation windows so metrics are comparable across checkpoints."""
    if source.ndim != 1:
        raise ValueError("Evaluation source must be a one-dimensional token tensor.")
    if block_size < 1 or batch_size < 1 or num_batches < 1:
        raise ValueError("block_size, batch_size, and num_batches must be positive.")
    if len(source) <= block_size:
        raise ValueError("Evaluation source must contain more tokens than block_size.")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    batches = []
    for _ in range(num_batches):
        starts = torch.randint(len(source) - block_size, (batch_size,), generator=generator)
        x = torch.stack([source[i:i + block_size] for i in starts])
        y = torch.stack([source[i + 1:i + block_size + 1] for i in starts])
        batches.append((x.to(device), y.to(device)))
    return batches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/small.json")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--overwrite-checkpoints", action="store_true", help="Explicitly replace existing final/best checkpoint files.")
    parser.add_argument("--resume", type=Path, default=None, help="Resume from a compatible training-resume checkpoint.")
    args = parser.parse_args()
    config = validate_training_config(load_config(args.config))

    seed = int(config["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data_manifest = None
    manifest_path = config.get("data_manifest_path")
    if manifest_path:
        data_manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        expected_dataset = config.get("dataset_id")
        if expected_dataset and data_manifest.get("dataset_id") != expected_dataset:
            raise ValueError("Dataset manifest ID does not match the training config.")
        if not data_manifest.get("training_ready"):
            raise ValueError("Dataset manifest is not marked training_ready; refusing to train.")
    corpus_path = Path(config["data_path"])
    expected_corpus_hash = data_manifest.get("corpus_sha256") if data_manifest else None
    dataset_snapshot = capture_dataset(corpus_path, expected_corpus_hash)
    corpus_bytes = dataset_snapshot.content
    corpus_sha256 = dataset_snapshot.sha256
    text = corpus_bytes.decode("utf-8")
    if not text.strip():
        raise ValueError("Training corpus is empty. Prepare a UTF-8 text corpus first.")

    tokenizer = ByteTokenizer()
    encoded = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    block_size = int(config["block_size"])
    split_at = int(len(encoded) * float(config.get("train_split", 0.9)))
    train_data, val_data = encoded[:split_at], encoded[split_at:]

    if len(train_data) <= block_size or len(val_data) <= block_size:
        raise ValueError(
            f"Corpus is too small for block_size={block_size}. "
            "Both training and validation sections must contain more than "
            f"{block_size} UTF-8 bytes; current sizes are {len(train_data)} and {len(val_data)}. "
            "Use a larger corpus or reduce block_size."
        )

    batch_size = int(config["batch_size"])

    def get_batch(source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        starts = torch.randint(len(source) - block_size, (batch_size,))
        x = torch.stack([source[i:i + block_size] for i in starts])
        y = torch.stack([source[i + 1:i + block_size + 1] for i in starts])
        return x.to(device), y.to(device)

    fixed_validation_batches = make_eval_batches(
        val_data, block_size, batch_size, int(config["eval_batches"]),
        seed=seed + 1, device=device,
    )

    model_config = {
        "vocab_size": tokenizer.vocab_size,
        "block_size": block_size,
        "n_embd": int(config["n_embd"]),
        "n_head": int(config["n_head"]),
        "n_layer": int(config["n_layer"]),
        "dropout": float(config["dropout"]),
    }
    model = ClusterLanguageModel(**model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )

    @torch.no_grad()
    def estimate_loss() -> dict[str, float]:
        model.eval()
        results = {}
        for name, source in (("train", train_data), ("validation", val_data)):
            losses = []
            if name == "validation":
                batches = fixed_validation_batches
            else:
                batches = [get_batch(source) for _ in range(int(config["eval_batches"]))]
            for xb, yb in batches:
                _, loss = model(xb, yb)
                losses.append(float(loss.item()))
            results[name] = sum(losses) / len(losses)
        model.train()
        return results

    max_steps = int(config["max_steps"]) if args.max_steps is None else args.max_steps
    if max_steps < 1:
        parser.error("--max-steps must be greater than zero.")
    eval_interval = int(config["eval_interval"])
    warmup_steps = int(config.get("warmup_steps", 0))
    min_lr_ratio = float(config.get("min_lr_ratio", 0.1))
    base_lr = float(config["learning_rate"])


    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    estimated_disk_bytes = estimate_required_disk_bytes(parameter_count, len(corpus_bytes))
    available_disk_bytes = shutil.disk_usage(output_dir).free
    if available_disk_bytes < estimated_disk_bytes:
        raise OSError(
            f"Insufficient free disk space: need approximately {estimated_disk_bytes} bytes, "
            f"have {available_disk_bytes} bytes."
        )
    event_logger = RunEventLogger(output_dir / "run_events.jsonl")
    log_path = output_dir / "metrics.csv"
    is_resuming = args.resume is not None
    start_step = 0
    best_val = math.inf
    resume_path = output_dir / "cluster_ai_resume.pt"
    checkpoint_paths = [output_dir / "cluster_ai_best.pt", output_dir / "cluster_ai.pt"]
    existing_checkpoints = [str(path) for path in checkpoint_paths if path.exists()]
    best_checkpoint_written = (output_dir / "cluster_ai_best.pt").is_file()
    if existing_checkpoints and not args.overwrite_checkpoints and not is_resuming:
        raise FileExistsError(
            "Refusing to overwrite existing checkpoint(s): " + ", ".join(existing_checkpoints)
            + ". Re-run with --overwrite-checkpoints only after backing up anything you need."
        )
    resume_training_config = dict(config)
    resume_training_config["max_steps"] = max_steps
    if is_resuming:
        resume_payload = torch.load(args.resume, map_location="cpu", weights_only=True)
        validate_resume_payload(
            resume_payload,
            model_config=model_config,
            tokenizer_config=tokenizer.to_dict(),
            training_config=resume_training_config,
            corpus_sha256=corpus_sha256,
        )
        model.load_state_dict(resume_payload["model_state_dict"], strict=True)
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        start_step = resume_payload["next_step"]
        best_val = float(resume_payload.get("best_validation_loss", math.inf))
        if not math.isfinite(best_val) and best_val != math.inf:
            raise ValueError("Resume checkpoint best_validation_loss must be finite or infinity.")
        restore_rng_state(resume_payload["rng_state"])
        if start_step > max_steps:
            raise ValueError("Resume checkpoint is beyond configured max_steps.")
    manifest_path = output_dir / "training_run.json"
    now = datetime.now(timezone.utc).isoformat()
    if is_resuming and manifest_path.is_file():
        run_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if run_manifest.get("corpus_sha256") != corpus_sha256 or run_manifest.get("training_config_sha256") != stable_json_sha256(resume_training_config):
            raise ValueError("Existing training run manifest does not match this resume request.")
        started_at = run_manifest.get("started_at", now)
        resume_count = int(run_manifest.get("resume_count", 0)) + 1
    else:
        started_at = now
        resume_count = 0

    def update_run_manifest(status: str, completed_steps: int, *, finished: bool = False) -> None:
        files = {}
        for label, path in (
            ("best_checkpoint", output_dir / "cluster_ai_best.pt"),
            ("final_checkpoint", output_dir / "cluster_ai.pt"),
            ("resume_checkpoint", resume_path),
        ):
            if path.is_file():
                files[label] = {"path": path.name, "sha256": sha256_file(path)}
        manifest = {
            "schema_version": 1,
            "status": status,
            "started_at": started_at,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat() if finished else None,
            "resume_count": resume_count,
            "completed_steps": completed_steps,
            "max_steps": max_steps,
            "model_config": model_config,
            "model_config_sha256": stable_json_sha256(model_config),
            "tokenizer": tokenizer.to_dict(),
            "tokenizer_sha256": stable_json_sha256(tokenizer.to_dict()),
            "training_config": resume_training_config,
            "training_config_sha256": stable_json_sha256(resume_training_config),
            "corpus_path": str(corpus_path),
            "corpus_sha256": corpus_sha256,
            "metrics_file": log_path.name,
            "files": files,
            "device": str(device),
            "best_validation_loss": best_val if math.isfinite(best_val) else None,
        }
        atomic_json_save(manifest, manifest_path)

    update_run_manifest("running", start_step)
    event_logger.emit("run_resumed" if is_resuming else "run_started", step=start_step,
                      details={"corpus_sha256": corpus_sha256, "device": str(device),
                               "estimated_disk_bytes": estimated_disk_bytes})

    print(f"Tokenizer: UTF-8 bytes ({tokenizer.vocab_size} tokens)")
    print(f"Parameters: {parameter_count:,}")
    print(f"Training bytes: {len(train_data):,} | Validation bytes: {len(val_data):,}")

    log_mode = "a" if is_resuming and log_path.exists() else "w"
    with log_path.open(log_mode, newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(
            log_file,
            fieldnames=["step", "train_loss", "validation_loss", "learning_rate"],
        )
        if log_mode == "w":
            writer.writeheader()

        for step in range(start_step, max_steps):
            current_lr = cosine_warmup_learning_rate(
                step, total_steps=max_steps, base_learning_rate=base_lr,
                warmup_steps=warmup_steps, min_lr_ratio=min_lr_ratio,
            )
            for group in optimizer.param_groups:
                group["lr"] = current_lr

            if step % eval_interval == 0 or step == max_steps - 1:
                event_logger.emit("validation_started", step=step)
                try:
                    metrics = estimate_loss()
                except Exception as exc:
                    event_logger.emit("run_failed", step=step, details={
                        "failure_class": classify_failure(exc), "error_type": type(exc).__name__
                    })
                    update_run_manifest("failed", step)
                    raise
                event_logger.emit("validation_completed", step=step, details=metrics)
                print(
                    f"step {step:>5} | train {metrics['train']:.4f} | "
                    f"validation {metrics['validation']:.4f} | lr {current_lr:.6g}"
                )
                writer.writerow({
                    "step": step,
                    "train_loss": metrics["train"],
                    "validation_loss": metrics["validation"],
                    "learning_rate": current_lr,
                })
                log_file.flush()

                if metrics["validation"] < best_val:
                    best_val = metrics["validation"]
                    checkpoint = {
                        "model_state_dict": model.state_dict(),
                        "model_config": model_config,
                        "tokenizer": tokenizer.to_dict(),
                        "training_config": config,
                        "validation_loss": best_val,
                        "step": step,
                        "parameter_count": parameter_count,
                        "checkpoint_metadata": checkpoint_metadata(model_config, tokenizer.to_dict()),
                        "data_provenance": {
                            "dataset_id": data_manifest.get("dataset_id") if data_manifest else "legacy_or_unspecified",
                            "corpus_sha256": data_manifest.get("corpus_sha256") if data_manifest else None,
                            "source_dataset_sha256": data_manifest.get("source_dataset_sha256") if data_manifest else None,
                        },
                    }
                    atomic_torch_save(
                        checkpoint,
                        output_dir / "cluster_ai_best.pt",
                        overwrite=(args.overwrite_checkpoints or is_resuming or best_checkpoint_written),
                    )
                    best_checkpoint_written = True
                    event_logger.emit("checkpoint_saved", step=step, details={"selection": "best"})

            xb, yb = get_batch(train_data)
            _, loss = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip_gradients(model.parameters(), float(config["grad_clip"]))
            optimizer.step()

            if (step + 1) % eval_interval == 0 or step == max_steps - 1:
                resume_payload = {
                    "resume_schema_version": 1,
                    "resume_metadata": {
                        "model_config_sha256": stable_json_sha256(model_config),
                        "tokenizer_sha256": stable_json_sha256(tokenizer.to_dict()),
                        "training_config_sha256": stable_json_sha256(resume_training_config),
                        "corpus_sha256": corpus_sha256,
                    },
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "next_step": step + 1,
                    "best_validation_loss": best_val,
                    "rng_state": capture_rng_state(),
                }
                atomic_torch_save(resume_payload, resume_path, overwrite=True)
                update_run_manifest("running", step + 1)

    # Keep final optimizer-updated weights separate from the best validation checkpoint.
    final_checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "tokenizer": tokenizer.to_dict(),
        "training_config": config,
        "validation_loss": best_val,
        "step": max_steps - 1,
        "optimizer_steps_completed": max_steps,
        "parameter_count": parameter_count,
        "checkpoint_metadata": checkpoint_metadata(model_config, tokenizer.to_dict()),
        "data_provenance": {
            "dataset_id": data_manifest.get("dataset_id") if data_manifest else "legacy_or_unspecified",
            "corpus_sha256": data_manifest.get("corpus_sha256") if data_manifest else None,
            "source_dataset_sha256": data_manifest.get("source_dataset_sha256") if data_manifest else None,
        },
    }
    atomic_torch_save(
        final_checkpoint, output_dir / "cluster_ai.pt", overwrite=(args.overwrite_checkpoints or is_resuming)
    )

    update_run_manifest("completed", max_steps, finished=True)
    event_logger.emit("run_completed", step=max_steps, details={"best_validation_loss": best_val})

    print(f"Training finished. Best validation loss: {best_val:.4f}")
    print(f"Final checkpoint: {output_dir / 'cluster_ai.pt'}")
    print(f"Best checkpoint: {output_dir / 'cluster_ai_best.pt'}")
    print(f"Experiment metrics: {log_path}")


if __name__ == "__main__":
    main()
