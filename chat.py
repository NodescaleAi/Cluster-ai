"""Interactive chat; responses are sampled from the loaded Cluster AI checkpoint."""

import argparse
from pathlib import Path

import torch

from cluster_ai.conversation import END_MARKER, ROLE_MARKERS, extract_assistant_reply, format_messages
from cluster_ai.checkpointing import load_checkpoint
from cluster_ai.model import ClusterLanguageModel
from cluster_ai.generation_limits import MAX_GENERATION_TOKENS
from cluster_ai.tokenizer import ByteTokenizer
from cluster_ai.knowledge import document_count, save_sources, search_knowledge
from cluster_ai.research import deep_search
from cluster_ai.research_answer import research_answer
from cluster_ai.assistant_runtime import answer_question
from cluster_ai.tool_runtime import read_webpage, run_python, search_web


def build_prompt(messages, tokenizer, block_size):
    """Keep newest messages that fit without cutting off role/prefix markers."""
    if not isinstance(block_size, int) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    working = list(messages)
    if not working:
        raise ValueError("messages must contain at least one message")

    while len(working) > 1:
        token_ids = tokenizer.encode(format_messages(working, add_assistant_prefix=True))
        if len(token_ids) <= block_size:
            return token_ids
        working.pop(0)

    latest = working[0]
    role = latest.get("role")
    if role not in ROLE_MARKERS:
        raise ValueError(f"unsupported latest message role: {role!r}")
    content = latest.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("latest message content must be a non-empty string")

    prefix_ids = tokenizer.encode(ROLE_MARKERS[role] + "\n")
    suffix_ids = tokenizer.encode("\n" + ROLE_MARKERS["assistant"])
    content = content.strip()
    budget = block_size - len(prefix_ids) - len(suffix_ids)
    if budget < 1:
        raise ValueError("block_size is too small for the chat role markers")

    # Binary search a character-aligned suffix to avoid splitting UTF-8 characters.
    low, high, best = 1, len(content), None
    while low <= high:
        middle = (low + high) // 2
        candidate_ids = tokenizer.encode(content[-middle:])
        if len(candidate_ids) <= budget:
            best = candidate_ids
            low = middle + 1
        else:
            high = middle - 1
    if best is None:
        raise ValueError("block_size is too small for any latest-message content")
    return prefix_ids + best + suffix_ids


def generate_reply(model, tokenizer, messages, device, max_new_tokens=512,
                   temperature=0.8, top_k=40, repetition_penalty=1.0):
    """Generate one assistant turn from model weights, stopping at conversation markers."""
    input_ids = build_prompt(messages, tokenizer, model.block_size)
    context = torch.tensor([input_ids], dtype=torch.long, device=device)
    stop_sequences = [
        tokenizer.encode("\n" + END_MARKER),
        tokenizer.encode("\n" + ROLE_MARKERS["user"]),
        tokenizer.encode("\n" + ROLE_MARKERS["system"]),
    ]
    with torch.inference_mode():
        output = model.generate(
            context,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            stop_sequences=stop_sequences,
        )[0].tolist()
    generated_ids = output[len(input_ids):]
    return extract_assistant_reply(tokenizer.decode(generated_ids))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="artifacts/cluster_ai.pt")
    parser.add_argument(
        "--max-new-tokens", type=int, default=512,
        help="Safety ceiling only; the model should stop earlier by predicting its end marker.",
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.0,
                        help="Optional token penalty; keep at 1.0 for the UTF-8 byte tokenizer.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference.")
    args = parser.parse_args()

    if not 1 <= args.max_new_tokens <= MAX_GENERATION_TOKENS:
        parser.error(f"--max-new-tokens must be between 1 and {MAX_GENERATION_TOKENS}.")
    if args.temperature <= 0:
        parser.error("--temperature must be greater than zero.")
    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")
    if not torch.isfinite(torch.tensor(args.repetition_penalty)) or args.repetition_penalty < 1.0:
        parser.error("--repetition-penalty must be finite and at least 1.0.")

    checkpoint_path = Path(args.checkpoint)
    model = tokenizer = checkpoint = None
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if checkpoint_path.is_file():
        torch.manual_seed(args.seed)
        checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
        tokenizer = ByteTokenizer.from_dict(checkpoint["tokenizer"])
        model = ClusterLanguageModel(**checkpoint["model_config"])
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.to(device).eval()
    elif not (
        __import__("os").getenv("CLUSTERAI_TEACHER_ENDPOINT")
        and __import__("os").getenv("CLUSTERAI_TEACHER_MODEL")
    ):
        parser.error(
            f"Checkpoint not found: {checkpoint_path}. Configure CLUSTERAI_TEACHER_ENDPOINT "
            "and CLUSTERAI_TEACHER_MODEL for API-only mode, or train a local checkpoint."
        )

    print("Cluster AI terminal chat")
    if checkpoint is not None:
        sft_metadata = checkpoint.get("sft")
        sft_stage = sft_metadata.get("stage") if isinstance(sft_metadata, dict) else None
        print(f"Device: {device} | checkpoint step: {checkpoint.get('step', 'unknown')}")
        print(f"Training stage: {sft_stage or 'pretraining_or_unknown'}")
        if not sft_stage:
            print("Note: this checkpoint is not marked as assistant-SFT; replies may be incoherent.")
    else:
        print("Mode: teacher API only (no local checkpoint found)")
    print("Replies are generated by the model, not a hardcoded response map.")
    print("Tools: /search QUERY | /open URL | /python CODE | /web QUESTION | /learn TOPIC | /knowledge | /exit")
    print("Questions automatically search the web and save readable sources locally; weights are unchanged.")

    history = []
    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if user_text.lower() in {"/exit", "/quit"}:
            print("Goodbye.")
            break
        if not user_text:
            continue
        if user_text.lower().startswith("/python "):
            code = user_text[8:].strip()
            try:
                result = run_python(code)
                if result["stdout"]:
                    print(result["stdout"], end="" if str(result["stdout"]).endswith("\n") else "\n")
                if result["stderr"]:
                    print("Python error/output:", result["stderr"])
                print(f"Python exit code: {result['returncode']}")
            except Exception as exc:
                print(f"Python tool failed: {type(exc).__name__}: {exc}")
            continue

        if user_text.lower().startswith("/search "):
            query = user_text[8:].strip()
            try:
                sources = search_web(query, max_results=6)
                saved = save_sources([s for s in sources if s.get("page_text")])
                if not sources:
                    print("No web results were returned.")
                for index, source in enumerate(sources, 1):
                    print(f"[{index}] {source.get('title', 'Untitled')} — {source['url']}")
                    if source.get("snippet"):
                        print(f"    {source['snippet'][:350]}")
                print(f"Saved {saved} readable pages to local knowledge. Web text is reference-only, not training data.")
            except Exception as exc:
                print(f"Web search failed: {type(exc).__name__}: {exc}")
            continue

        if user_text.lower().startswith("/open "):
            url = user_text[6:].strip()
            try:
                page = read_webpage(url)
                print(f"Source: {page['url']}")
                print(page["text"])
            except Exception as exc:
                print(f"Webpage reader failed: {type(exc).__name__}: {exc}")
            continue

        if user_text.lower() == "/knowledge":
            print(f"Saved web sources: {document_count()}")
            continue
        if user_text.lower().startswith("/learn "):
            query = user_text[7:].strip()
            if not query:
                print("Usage: /learn TOPIC")
                continue
            try:
                sources = deep_search(query, max_results=6)
                saved = save_sources(sources)
                print(f"Found {len(sources)} sources; saved/updated {saved}.")
                for index, source in enumerate(sources, 1):
                    print(f"[{index}] {source['title']} — {source['url']}")
                print("These notes are available for retrieval; model weights are unchanged.")
            except Exception as exc:
                print(f"Web research failed: {type(exc).__name__}: {exc}")
            continue

        if user_text.lower().startswith("/web "):
            query = user_text[5:].strip()
            try:
                sources = deep_search(query, max_results=6)
                saved = save_sources([s for s in sources if s.get("page_text")])
                print(research_answer(query))
                print(f"Saved/updated {saved} readable sources.")
            except Exception as exc:
                print(f"Web research failed: {type(exc).__name__}: {exc}")
            continue

        # Every ordinary user turn is search-grounded automatically.
        history.append({"role": "user", "content": user_text})
        try:
            def local_answer(prompt):
                if model is None or tokenizer is None:
                    return "Teacher API is unavailable and no local checkpoint is installed. Configure the API or train/download a checkpoint."
                local_messages = history[:-1] + [{"role": "user", "content": prompt}]
                return generate_reply(
                    model, tokenizer, local_messages, device,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    repetition_penalty=args.repetition_penalty,
                )

            result = answer_question(user_text, local_answer, search=True)
            print("Cluster AI (" + result["provider"] + "): " + result["answer"])
            if result["sources"]:
                print("\nSources:")
                for index, source in enumerate(result["sources"][:3], 1):
                    print("[" + str(index) + "] " + source.get("title", "Untitled") + " — " + source["url"])
            else:
                print("Sources: no live web results were available.")
            print("Knowledge saved/updated: " + str(result["saved"]) + " source(s)")
            history.append({"role": "assistant", "content": result["answer"]})
        except Exception as exc:
            print("Cluster AI error: " + type(exc).__name__ + ": " + str(exc))

if __name__ == "__main__":
    main()
