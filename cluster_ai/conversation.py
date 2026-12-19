"""Conversation formatting helpers with a learned assistant end marker."""

from __future__ import annotations

from typing import Iterable, Mapping

ROLE_MARKERS = {
    "system": "### System:",
    "user": "### User:",
    "assistant": "### Assistant:",
}
END_MARKER = "### End:"
_STOP_MARKERS = (*ROLE_MARKERS.values(), END_MARKER)


def format_messages(
    messages: Iterable[Mapping[str, str]],
    *,
    add_assistant_prefix: bool = False,
) -> str:
    """Serialize messages; assistant turns end with a learnable text marker."""
    parts: list[str] = []
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise TypeError(f"message {index} must be an object")
        role = message.get("role")
        content = message.get("content")
        if role not in ROLE_MARKERS:
            raise ValueError(f"message {index} has unsupported role: {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"message {index} content must be a non-empty string")
        part = f"{ROLE_MARKERS[role]}\n{content.strip()}"
        if role == "assistant":
            part += f"\n{END_MARKER}"
        parts.append(part)
    if add_assistant_prefix:
        parts.append(ROLE_MARKERS["assistant"])
    return "\n".join(parts)


def extract_assistant_reply(generated_text: str) -> str:
    """Keep only the first assistant reply, excluding its end marker."""
    if not isinstance(generated_text, str):
        raise TypeError("generated_text must be a string")
    end = len(generated_text)
    for marker in _STOP_MARKERS:
        position = generated_text.find("\n" + marker)
        if position >= 0:
            end = min(end, position)
    return generated_text[:end].strip()
