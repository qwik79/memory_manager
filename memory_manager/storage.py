"""Small helpers shared by memory tiers: identifiers, paths, tokens, and text."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

# Tokens match SQLite FTS5's ``unicode61`` tokenizer closely enough that terms
# computed here line up with the terms FTS5 indexes: runs of letters/digits,
# lower-cased, with underscores and punctuation acting as separators.
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

STOPWORDS = frozenset(
    """
    a about above after again all also am an and any are as at be because been before
    being below between both but by can could did do does doing done down during each
    few for from further had has have having he her here hers herself him himself his
    how i if in into is it its itself just let me more most my myself no nor not now of
    off on once only or other our ours ourselves out over own please same she should so
    some such than that the their theirs them themselves then there these they this
    those through to too under until up us very was we were what when where which while
    who whom why will with would you your yours yourself yourselves
    """.split()
)


def safe_id(value: str | None, default: str = "default") -> str:
    """Return a filesystem- and URL-safe identifier."""
    value = value or default
    cleaned = "".join(c for c in value if c.isalnum() or c in ("-", "_"))[:100]
    return cleaned or default


def default_home() -> Path:
    """Directory for durable memory state (``$MEMORY_MANAGER_HOME`` overrides)."""
    configured = os.environ.get("MEMORY_MANAGER_HOME")
    if configured:
        return Path(configured)
    return Path.home() / ".local" / "share" / "memory_manager"


def default_db_path() -> Path:
    """SQLite database path (``$MEMORY_MANAGER_DB`` overrides)."""
    configured = os.environ.get("MEMORY_MANAGER_DB")
    if configured:
        return Path(configured)
    return default_home() / "memory.sqlite3"


def estimate_tokens(text: str, overhead: int = 0) -> int:
    """Conservative token estimate for local budgeting without model tokenizers."""
    return max(0, len(text) // 4 + overhead)


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens, aligned with the FTS5 ``unicode61`` tokenizer."""
    return _TOKEN_RE.findall(text.lower())


def query_terms(text: str) -> list[str]:
    """Distinct, non-stopword tokens of a search query, in order of appearance."""
    return [t for t in dict.fromkeys(tokenize(text)) if t not in STOPWORDS]


def dumps(value: Any) -> str:
    return json.dumps(value, default=str, sort_keys=True)


def loads(value: str | None, default: Any) -> Any:
    """Decode a JSON column, falling back to ``default`` on missing/corrupt data."""
    if not value:
        return default
    try:
        decoded = json.loads(value)
    except (TypeError, ValueError):
        return default
    return decoded if isinstance(decoded, type(default)) else default


def clip(text: str, limit: int) -> str:
    """Collapse whitespace and truncate to ``limit`` characters."""
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: max(0, limit - 1)].rstrip() + "…"
