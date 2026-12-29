"""Generate review-pending synthetic conversation candidates from an OpenAI-compatible teacher."""
from __future__ import annotations
import argparse, json, os, urllib.error, urllib.request
from pathlib import Path
from typing import Any

DOMAINS = ("everyday_conversation", "general_knowledge", "writing_and_explanations", "mathematics", "logic_and_reasoning", "programming", "debugging", "multilingual_dialogue")
LANGUAGES = ("en", "hi", "hinglish")

def build_teacher_prompt(domain: str, language: str) -> str:
    if domain not in DOMAINS or language not in LANGUAGES:
        raise ValueError("Unsupported domain or language.")
    return (
        "Create one original, high-quality multi-turn assistant training example. "
        "Return JSON only with exactly one key: messages. messages must be an array "
        "of 4 to 8 objects with role and content; roles must alternate user/assistant "
        "and start with user. Do not include system messages. The assistant must be "
        "accurate, clear, appropriately detailed, and honest about uncertainty. "
        "For math, verify the result. For programming, provide correct code and "
        "explain it. Avoid personal data, secrets, copyrighted text, unsafe guidance, "
        "fabricated citations, and claims that require current browsing. "
        f"Topic domain: {domain}. Conversation language: {language}. "
        "Keep the conversation natural and include at least one useful follow-up."
    )

def parse_teacher_content(content: str) -> list[dict[str, str]]:
    payload = json.loads(content.strip())
    if not isinstance(payload, dict) or set(payload) != {"messages"}:
        raise ValueError("Teacher response must be a JSON object containing only messages.")
    messages = payload["messages"]
    if not isinstance(messages, list) or not 4 <= len(messages) <= 8:
        raise ValueError("Teacher messages must contain between 4 and 8 turns.")
    normalized, expected_role = [], "user"
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise ValueError(f"Turn {index} must contain exactly role and content.")
        if message["role"] != expected_role:
            raise ValueError("Teacher roles must alternate, beginning with user.")
        if not isinstance(message["content"], str) or not message["content"].strip():
            raise ValueError(f"Turn {index} content must be non-empty text.")
        normalized.append({"role": expected_role, "content": message["content"].strip()})
        expected_role = "assistant" if expected_role == "user" else "user"
    if normalized[-1]["role"] != "assistant":
        raise ValueError("Conversation must end with an assistant response.")
    return normalized

def request_teacher(endpoint: str, model: str, prompt: str, api_key: str | None, timeout: int) -> str:
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.7, "response_format": {"type": "json_object"}}).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Teacher request failed: {type(exc).__name__}: {exc}") from exc
    try:
        content = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Teacher endpoint returned an unsupported chat-completions response.") from exc
    if not isinstance(content, str):
        raise ValueError("Teacher response content must be a string.")
    return content

def make_candidate(index: int, domain: str, language: str, messages: list[dict[str, str]], teacher_model: str, endpoint: str) -> dict[str, Any]:
    return {"metadata": {
        "dataset_id": "cluster-flash-teacher-candidates-v1",
        "example_id": f"cftc-{index:06d}",
        "source": f"Teacher-generated original draft via configured OpenAI-compatible endpoint: {endpoint}",
        "author": f"Teacher model: {teacher_model}",
        "license": "Pending rights review; teacher-generated draft; no redistribution authorization",
        "permission_basis": "ai_generated_original_draft",
        "review_status": "pending_human_review",
        "language": language,
        "topic_tags": [domain],
        "topic_tag_status": "pending_human_review",
        "generation_provenance": {"method": "teacher_chat_completions", "teacher_model": teacher_model, "domain": domain, "language": language},
    }, "messages": messages}

def generate_candidates(endpoint: str, model: str, count: int, output: Path, api_key: str | None = None, timeout: int = 90, domains: tuple[str, ...] = DOMAINS, languages: tuple[str, ...] = LANGUAGES) -> int:
    if count < 1 or timeout < 1 or not domains or not languages:
        raise ValueError("count, timeout, domains and languages must be non-empty/positive.")
    if any(item not in DOMAINS for item in domains) or any(item not in LANGUAGES for item in languages):
        raise ValueError("Unsupported domain or language.")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing candidate file: {output}")
    rows = []
    for index in range(1, count + 1):
        domain, language = domains[(index - 1) % len(domains)], languages[(index - 1) % len(languages)]
        content = request_teacher(endpoint, model, build_teacher_prompt(domain, language), api_key, timeout)
        rows.append(make_candidate(index, domain, language, parse_teacher_content(content), model, endpoint))
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return len(rows)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=os.environ.get("CLUSTERAI_TEACHER_ENDPOINT", "http://127.0.0.1:8000/v1/chat/completions"))
    parser.add_argument("--model", default=os.environ.get("CLUSTERAI_TEACHER_MODEL", "teacher"))
    parser.add_argument("--api-key-env", default="CLUSTERAI_TEACHER_API_KEY", help="Environment variable holding the optional endpoint API key.")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--output", type=Path, default=Path("data/native/cluster_flash_teacher_candidates_v1.jsonl"))
    args = parser.parse_args()
    if not args.endpoint.startswith(("http://", "https://")):
        parser.error("--endpoint must be an HTTP(S) URL")
    if not args.model.strip():
        parser.error("--model must be non-empty")
    try:
        count = generate_candidates(args.endpoint, args.model, args.count, args.output, os.environ.get(args.api_key_env), args.timeout)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(f"Generated {count} candidates; all remain pending human and rights review: {args.output}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
