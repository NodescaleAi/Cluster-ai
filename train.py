"""Train the first Cluster AI language model from randomly initialized weights."""

import argparse
import json
import math
import random
from pathlib import Path

import torch

from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import CharTokenizer


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/small.json")
    args = parser.parse_args()
    config = load_config(args.config)

    seed = int(config["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    text = Path(config["data_path"]).read_text(encoding="utf-8")
    tokenizer = CharTokenizer(text)
    encoded = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    if len(encoded) < int(config["block_size"]) + 2:
        raise ValueError("Training corpus is too short for the configured block_size.")

    split = max(1, int(len(encoded) * 0.8))
    train_data = encoded[:split]
    val_data = encoded[split:]
    if len(val_data) <= int(config["block_size"]):
        val_data = train_data

    block_size = int(config["block_size"])
    batch_size = int(config["batch_size"])

    def get_batch(source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if len(source) <= block_size:
            raise ValueError("Not enough tokens to create a training batch.")
        starts = torch.randint(len(source) - block_size, (batch_size,))
        x = torch.stack([source[i:i + block_size] for i in starts])
        y = torch.stack([source[i + 1:i + block_size + 1] for i in starts])
        return x.to(device), y.to(device)

    model = ClusterLanguageModel(
        vocab_size=tokenizer.vocab_size,
        block_size=block_size,
        n_embd=int(config["n_embd"]),
        n_head=int(config["n_head"]),
        n_layer=int(config["n_layer"]),
        dropout=float(config["dropout"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"])
    )

    @torch.no_grad()
    def estimate_loss() -> dict[str, float]:
        model.eval()
        results = {}
        for name, source in (("train", train_data), ("validation", val_data)):
            losses = []
            for _ in range(int(config["eval_batches"])):
                xb, yb = get_batch(source)
                _, loss = model(xb, yb)
                losses.append(float(loss.item()))
            results[name] = sum(losses) / len(losses)
        model.train()
        return results

    max_steps = int(config["max_steps"])
    eval_interval = int(config["eval_interval"])
    best_val = math.inf
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Vocabulary: {tokenizer.vocab_size} characters | Parameters: {sum(p.numel() for p in model.parameters()):,}")

    for step in range(max_steps):
        if step % eval_interval == 0 or step == max_steps - 1:
            metrics = estimate_loss()
            print(f"step {step:>5} | train {metrics['train']:.4f} | validation {metrics['validation']:.4f}")
            if metrics["validation"] < best_val:
                best_val = metrics["validation"]
                checkpoint = {
                    "model_state_dict": model.state_dict(),
                    "model_config": {
                        "vocab_size": tokenizer.vocab_size,
                        "block_size": block_size,
                        "n_embd": int(config["n_embd"]),
                        "n_head": int(config["n_head"]),
                        "n_layer": int(config["n_layer"]),
                        "dropout": float(config["dropout"]),
                    },
                    "tokenizer": tokenizer.to_dict(),
                    "training_config": config,
                    "validation_loss": best_val,
                    "step": step,
                }
                torch.save(checkpoint, output_dir / "cluster_ai.pt")

        xb, yb = get_batch(train_data)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["grad_clip"]))
        optimizer.step()

    print(f"Training finished. Best validation loss: {best_val:.4f}")
    print(f"Checkpoint: {output_dir / 'cluster_ai.pt'}")


if __name__ == "__main__":
    main()
