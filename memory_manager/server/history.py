"""Pure helpers for OpenAI-style message lists (no web framework needed).

Chat clients resend the whole conversation on every request. To avoid storing
it again each time, every user/assistant message gets a stable fingerprint
(``ref``) from its role, text, and how many identical messages precede it. The
fingerprint is unaffected by a client trimming old messages, and it tells
repeated messages ("continue", "yes") apart.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Any

from ..metrics import FOOTER_MARKER
from ..storage import estimate_tokens

COMMAND_PREFIX = "/memory"
_FOOTER_RE = re.compile(r"\s*(?:---\s*)?" + re.escape(FOOTER_MARKER) + r"[^\n]*\s*\Z")
_REASONING_RE = re.compile(r"<(think|thinking|reasoning)>.*?</\1>\s*", re.DOTALL | re.IGNORECASE)
_UNCLOSED_REASONING_RE = re.compile(r"\A\s*<(think|thinking|reasoning)>.*\Z", re.DOTALL | re.IGNORECASE)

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


def strip_reasoning(text: str) -> str:
    """Remove ``<think>…</think>``-style reasoning that some models emit inline."""
    text = _REASONING_RE.sub("", text)
    return "" if _UNCLOSED_REASONING_RE.match(text) else text


def strip_footer(text: str) -> str:
    return _FOOTER_RE.sub("", text)


def is_command(message: dict[str, Any]) -> bool:
    return message.get("role") == "user" and message_text(message).strip().startswith(COMMAND_PREFIX)


def _with_text(message: dict[str, Any], text: str) -> dict[str, Any]:
    if isinstance(message.get("content"), str):
        return {**message, "content": text}
    return message  # multimodal assistant content is rare; leave it untouched


def clean_history(messages: list[dict[str, Any]], remove_reasoning: bool = True) -> list[dict[str, Any]]:
    """Remove proxy artifacts so they are neither fingerprinted, stored, nor resent.

    * ``/memory …`` commands and the proxy's answers to them;
    * verbose footers appended to assistant replies;
    * inline reasoning blocks in assistant history (optional).
    """
    cleaned: list[dict[str, Any]] = []
    skip_reply = False
    for message in messages:
        if is_command(message):
            skip_reply = True
            continue
        if message.get("role") == "assistant":
            text = message_text(message)
            if skip_reply and text.lstrip().startswith(FOOTER_MARKER):
                skip_reply = False
                continue
            new_text = strip_footer(text)
            if remove_reasoning:
                new_text = strip_reasoning(new_text)
            if new_text != text:
                message = _with_text(message, new_text.strip())
        skip_reply = False
        cleaned.append(message)
    return cleaned


def inject_into_last_user(messages: list[dict[str, Any]], block: str) -> list[dict[str, Any]] | None:
    """Prefix ``block`` to the final message if it is a user turn; else ``None``."""
    if not block or not messages or messages[-1].get("role") != "user":
        return None
    last = dict(messages[-1])
    wrapped = f"<memory_context>\n{block}\n</memory_context>\n\n"
    content = last.get("content")
    if isinstance(content, list):
        last["content"] = [{"type": "text", "text": wrapped}, *content]
    else:
        last["content"] = wrapped + (content if isinstance(content, str) else "")
    return [*messages[:-1], last]
