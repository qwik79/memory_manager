"""Server configuration, from environment variables and/or CLI flags."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


def _env(name: str, default: Any, cast: type = str) -> Any:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    if cast is bool:
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return cast(raw)


@dataclass
class ServerConfig:
    """Settings for the memory proxy.

    Every field can be set with the environment variable ``MEMORY_<FIELD>``
    (upper-cased), e.g. ``MEMORY_UPSTREAM_URL``.
    """

    # Where real inference happens: any OpenAI-compatible base URL.
    upstream_url: str = "http://127.0.0.1:11434/v1"  # Ollama; LM Studio: http://127.0.0.1:1234/v1
    upstream_api_key: str | None = None
    upstream_timeout: float = 600.0

    # Listening address and optional client authentication.
    host: str = "127.0.0.1"
    port: int = 8484
    api_key: str | None = None  # if set, clients must send it as a Bearer token

    # Memory storage.
    db_path: Path | None = None
    default_session: str = "default"

    # Prompt budgeting (tokens): the model's context window, room kept for the
    # reply, and the share of the rest that the memory block may use.
    context_tokens: int = 8192
    reply_reserve_tokens: int = 1024
    memory_share: float = 0.35

    # Compaction.
    keep_recent: int = 6
    background_compaction: bool = True
    summarizer: str = "heuristic"  # or "ollama"
    summarizer_model: str = "qwen2.5:1.5b"
    summarizer_url: str = "http://127.0.0.1:11434/api/chat"

    # Test hook: an httpx transport to use instead of the network.
    upstream_transport: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.db_path is not None:
            self.db_path = Path(self.db_path)
        if self.context_tokens <= self.reply_reserve_tokens:
            raise ValueError("context_tokens must exceed reply_reserve_tokens")
        if not 0.05 <= self.memory_share <= 0.9:
            raise ValueError("memory_share must be between 0.05 and 0.9")
        if self.summarizer not in ("heuristic", "ollama"):
            raise ValueError("summarizer must be 'heuristic' or 'ollama'")
        self.upstream_url = self.upstream_url.rstrip("/")

    @classmethod
    def from_env(cls, **overrides: Any) -> "ServerConfig":
        values: dict[str, Any] = {}
        for f in fields(cls):
            if f.name == "upstream_transport":
                continue
            default = f.default
            cast = {int: int, float: float, bool: bool}.get(type(default), str)
            if f.name == "db_path":
                cast = Path
            value = _env(f"MEMORY_{f.name.upper()}", None, cast)
            if value is not None:
                values[f.name] = value
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)

    @property
    def prompt_budget(self) -> int:
        return self.context_tokens - self.reply_reserve_tokens
