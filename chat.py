"""Interactive multi-turn terminal chat with short, balanced, and long replies."""

import argparse
from pathlib import Path

import torch

from cluster_ai.conversation import extract_assistant_reply, format_messages
from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import ByteTokenizer

RESPONSE_TOKENS = {"short": 48, "balanced": 128, "long": 320}


def build_prompt(messages, tokenizer, block_size):
    """Keep newest messages that fit; truncate an oversized latest user prompt."""
    working = list(messages)
    while len(working) > 1:
        token_ids = tokenizer.encode(
            format_messages(working, add_assistant_prefix=True)
        )
        if len(token_ids) <= block_size:
            return token_ids
        working.pop(0)

    token_ids = tokenizer.encode(
        format_messages(working, add_assistant_prefix=True)
    )
    return token_ids[-block_size:] if len(token_ids) > block_size else token_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="artifacts/cluster_ai.pt")
    parser.add_argument(
        "--response-length", choices=tuple(RESPONSE_TOKENS), default="balanced",
        help="Maximum generated UTF-8 byte tokens for each reply.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    max_new_tokens = (
        args.max_new_tokens
        if args.max_new_tokens is not None
        else RESPONSE_TOKENS[args.response_length]
    )
    if max_new_tokens < 0:
        parser.error("--max-new-tokens must be zero or greater.")
    if args.temperature <= 0:
        parser.error("--temperature must be greater than zero.")
    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        parser.error(
            f"Checkpoint not found: {checkpoint_path}. "
            "Train first with: python train.py --config configs/small.json"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    tokenizer = ByteTokenizer.from_dict(checkpoint["tokenizer"])
    model = ClusterLanguageModel(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    history = []
    print("Cluster AI terminal chat")
    print(f"Device: {device} | checkpoint step: {checkpoint.get('step', 'unknown')}")
    print("Reply length:", args.response_length)
    print("Commands: /short, /balanced, /long, /exit")
    print("Research prototype: answer quality depends on the training corpus.")

    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        command = user_text.lower()
        if command in {"/exit", "/quit"}:
            print("Goodbye.")
            break
        if command in {"/short", "/balanced", "/long"}:
            args.response_length = command[1:]
            if args.max_new_tokens is None:
                max_new_tokens = RESPONSE_TOKENS[args.response_length]
            print(f"Reply length set to {args.response_length} ({max_new_tokens} tokens).")
            continue
        if not user_text:
            continue

        history.append({"role": "user", "content": user_text})
        input_ids = build_prompt(history, tokenizer, model.block_size)
        context = torch.tensor([input_ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            output = model.generate(
                context,
                max_new_tokens=max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                repetition_penalty=1.08,
            )[0].tolist()

        # Slice token IDs rather than decoded characters; UTF-8 chars span bytes.
        generated_ids = output[len(input_ids):]
        response = extract_assistant_reply(tokenizer.decode(generated_ids))
        print(f"Cluster AI: {response}")
        if response:
            history.append({"role": "assistant", "content": response})


if __name__ == "__main__":
    main()
