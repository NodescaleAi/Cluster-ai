"""Generate text from a trained Cluster AI checkpoint."""

import argparse
from pathlib import Path

import torch

from cluster_ai.checkpointing import load_checkpoint, resolve_checkpoint
from cluster_ai.model import ClusterLanguageModel
from cluster_ai.generation_limits import MAX_GENERATION_TOKENS
from cluster_ai.tokenizer import ByteTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None, help="Explicit checkpoint file; overrides --checkpoint-kind.")
    parser.add_argument("--checkpoint-dir", default="artifacts")
    parser.add_argument("--checkpoint-kind", choices=("best", "final", "latest"), default="final")
    parser.add_argument("--prompt", default="Cluster AI")
    parser.add_argument("--tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--greedy", action="store_true", help="Use deterministic argmax decoding.")
    args = parser.parse_args()

    if args.tokens < 0 or args.tokens > MAX_GENERATION_TOKENS:
        parser.error(f"--tokens must be between 0 and {MAX_GENERATION_TOKENS}.")
    if args.temperature <= 0 or not torch.isfinite(torch.tensor(args.temperature)):
        parser.error("--temperature must be finite and greater than zero.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        checkpoint_path = Path(args.checkpoint) if args.checkpoint else resolve_checkpoint(
            args.checkpoint_dir, args.checkpoint_kind
        )
        checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(f"Invalid or unreadable checkpoint: {exc}")
    tokenizer = ByteTokenizer.from_dict(checkpoint["tokenizer"])
    model = ClusterLanguageModel(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    context = torch.tensor(
        [tokenizer.encode(args.prompt or " ")], dtype=torch.long, device=device
    )
    output = model.generate(
        context, args.tokens, args.temperature, do_sample=not args.greedy
    )[0].tolist()
    print(tokenizer.decode(output))


if __name__ == "__main__":
    main()
