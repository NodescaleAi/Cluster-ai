"""Generate text from a trained Cluster AI checkpoint."""

import argparse

import torch

from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import CharTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="artifacts/cluster_ai.pt")
    parser.add_argument("--prompt", default="Cluster AI")
    parser.add_argument("--tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    if args.tokens < 0:
        parser.error("--tokens must be zero or greater.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    tokenizer = CharTokenizer.from_dict(checkpoint["tokenizer"])
    model = ClusterLanguageModel(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    prompt = args.prompt
    if not prompt:
        prompt = tokenizer.chars[0]
    try:
        input_ids = tokenizer.encode(prompt)
    except ValueError as exc:
        parser.error(str(exc))
    context = torch.tensor([input_ids], dtype=torch.long, device=device)
    output = model.generate(context, args.tokens, args.temperature)[0].tolist()
    print(tokenizer.decode(output))


if __name__ == "__main__":
    main()
