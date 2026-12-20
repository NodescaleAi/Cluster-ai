"""Generate text from a trained Cluster AI checkpoint."""

import argparse

import torch

from cluster_ai.checkpointing import load_checkpoint
from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import ByteTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="artifacts/cluster_ai.pt")
    parser.add_argument("--prompt", default="Cluster AI")
    parser.add_argument("--tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    if args.tokens < 0:
        parser.error("--tokens must be zero or greater.")
    if args.temperature <= 0 or not torch.isfinite(torch.tensor(args.temperature)):
        parser.error("--temperature must be finite and greater than zero.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        checkpoint = load_checkpoint(args.checkpoint, map_location=device)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(f"Invalid or unreadable checkpoint: {exc}")
    tokenizer = ByteTokenizer.from_dict(checkpoint["tokenizer"])
    model = ClusterLanguageModel(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    context = torch.tensor(
        [tokenizer.encode(args.prompt or " ")], dtype=torch.long, device=device
    )
    output = model.generate(context, args.tokens, args.temperature)[0].tolist()
    print(tokenizer.decode(output))


if __name__ == "__main__":
    main()
