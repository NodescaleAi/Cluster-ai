"""Interactive terminal chat with a trained Cluster AI checkpoint."""

import argparse
from pathlib import Path

import torch

from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import ByteTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="artifacts/cluster_ai.pt")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be zero or greater.")
    if args.temperature <= 0:
        parser.error("--temperature must be greater than zero.")

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        parser.error(
            f"Checkpoint not found: {checkpoint_path}. "
            "Run training first with: python train.py --config configs/small.json --max-steps 20"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    tokenizer = ByteTokenizer.from_dict(checkpoint["tokenizer"])
    model = ClusterLanguageModel(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Cluster AI terminal test")
    print(f"Device: {device} | checkpoint step: {checkpoint.get('step', 'unknown')}")
    print("Experimental model: responses may be incoherent. Type /exit to quit.")

    while True:
        try:
            prompt = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if prompt.lower() in {"/exit", "/quit"}:
            print("Goodbye.")
            break
        if not prompt:
            continue

        context = torch.tensor(
            [tokenizer.encode(prompt)], dtype=torch.long, device=device
        )
        with torch.inference_mode():
            output = model.generate(
                context, args.max_new_tokens, args.temperature
            )[0].tolist()
        response = tokenizer.decode(output)[len(prompt):]
        print(f"Cluster AI: {response}")


if __name__ == "__main__":
    main()
