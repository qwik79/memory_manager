"""Pure helpers for OpenAI-style message lists (no web framework needed).

Chat clients resend the whole conversation on every request. To avoid storing
it again each time, every user/assistant message gets a stable fingerprint
(``ref``) from its role, text, and how many identical messages precede it. The
fingerprint is unaffected by a client trimming old messages, and it tells
repeated messages ("continue", "yes") apart.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Any

from ..storage import estimate_tokens

RECORDED_ROLES = ("user", "assistant")
SYSTEM_ROLES = ("system", "developer")


def message_text(message: dict[str, Any]) -> str:
    """Plain text of a message; multimodal parts contribute their text parts."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") in ("text", "input_text")
        ]
        return "\n".join(p for p in parts if isinstance(p, str))
    return ""


def _ref(role: str, text: str, occurrence: int) -> str:
    digest = hashlib.sha256(f"{role}\0{text}\0{occurrence}".encode("utf-8")).hexdigest()
    return f"msg:{digest[:32]}"


def message_refs(messages: list[dict[str, Any]]) -> list[str | None]:
    """Fingerprint per message (``None`` for roles/messages that are not recorded)."""
    seen: Counter[tuple[str, str]] = Counter()
    refs: list[str | None] = []
    for message in messages:
        role = str(message.get("role", ""))
        text = message_text(message).strip()
        if role not in RECORDED_ROLES or not text:
            refs.append(None)
            continue
        key = (role, text)
        refs.append(_ref(role, text, seen[key]))
        seen[key] += 1
    return refs


def next_ref(messages: list[dict[str, Any]], role: str, text: str) -> str:
    """Fingerprint a message would get if appended after ``messages``."""
    text = text.strip()
    occurrence = sum(1 for m in messages if m.get("role") == role and message_text(m).strip() == text)
    return _ref(role, text, occurrence)


def message_tokens(message: dict[str, Any]) -> int:
    extra = len(str(message.get("tool_calls", ""))) if message.get("tool_calls") else 0
    return estimate_tokens(message_text(message), overhead=8) + extra // 4


def split_system(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate leading system/developer messages from the conversation."""
    index = 0
    while index < len(messages) and messages[index].get("role") in SYSTEM_ROLES:
        index += 1
    return messages[:index], messages[index:]


def select_tail(conversation: list[dict[str, Any]], budget_tokens: int) -> int:
    """Start index of the longest conversation suffix that fits ``budget_tokens``.

    Cuts only happen just before a ``user`` message, so assistant tool calls are
    never separated from their tool results. The final turn (from the last user
    message on) is always kept, even if it alone exceeds the budget.
    """
    if not conversation:
        return 0
    user_starts = [i for i, m in enumerate(conversation) if m.get("role") == "user"]
    if not user_starts or user_starts[0] != 0:
        user_starts = [0, *user_starts]
    suffix_tokens = [0] * (len(conversation) + 1)
    for i in range(len(conversation) - 1, -1, -1):
        suffix_tokens[i] = suffix_tokens[i + 1] + message_tokens(conversation[i])
    for start in user_starts:  # earliest first => longest fitting suffix
        if suffix_tokens[start] <= budget_tokens:
            return start
    return user_starts[-1]


def inject_system(system: list[dict[str, Any]], memory_block: str) -> list[dict[str, Any]]:
    """Append the memory block to the client's first system message (or add one)."""
    if not memory_block:
        return list(system)
    if not system:
        return [{"role": "system", "content": memory_block}]
    first = dict(system[0])
    content = first.get("content")
    if isinstance(content, list):
        first["content"] = [*content, {"type": "text", "text": "\n\n" + memory_block}]
    else:
        base = content if isinstance(content, str) else ""
        first["content"] = f"{base}\n\n{memory_block}" if base else memory_block
    return [first, *system[1:]]
