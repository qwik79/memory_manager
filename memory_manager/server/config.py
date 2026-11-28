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

    # Prompt budgeting (tokens): the model's context window (0 = ask the upstream:
    # llama-server /props or Ollama /api/ps, falling back to 8192), room kept for
    # the reply, and the share of the rest that the memory block may use.
    context_tokens: int = 8192
    reply_reserve_tokens: int = 1024
    memory_share: float = 0.35
    # When history must be trimmed, trim down to this share of its budget so the
    # cut point moves rarely and upstream prompt (KV) caches stay valid.
    trim_hysteresis: float = 0.7
    # "split": stable memory in the system message, per-turn recall in the last
    # user turn (prompt-cache friendly). "system": everything in the system message.
    memory_placement: str = "split"
    # Learn the real tokens-per-estimate ratio from upstream usage reports.
    calibrate_tokens: bool = True
    # Drop <think>…</think> blocks from assistant history and recorded replies.
    strip_reasoning: bool = True

    # Optional semantic retrieval via any OpenAI-compatible /v1/embeddings endpoint.
    embed_url: str | None = None
    embed_model: str = "nomic-embed-text"
    embed_api_key: str | None = None
    embed_query_prefix: str = ""
    embed_document_prefix: str = ""

    # Diagnostics. verbose="footer" appends a one-line memory summary to replies
    # (stripped again from history); per session via "/memory verbose on|off" or
    # per request via the X-Memory-Verbose header. Chat commands ("/memory ...")
    # are answered by the proxy and never reach the model.
    verbose: str = "off"
    commands: bool = True
    metrics_log: Path | None = None  # JSONL file for periodic metric snapshots
    metrics_interval: float = 300.0
    request_log_retention_days: float = 30.0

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
        if self.metrics_log is not None:
            self.metrics_log = Path(self.metrics_log)
        if self.context_tokens and self.context_tokens <= self.reply_reserve_tokens:
            raise ValueError("context_tokens must exceed reply_reserve_tokens")
        if self.verbose not in ("off", "footer"):
            raise ValueError("verbose must be 'off' or 'footer'")
        if self.memory_placement not in ("split", "system"):
            raise ValueError("memory_placement must be 'split' or 'system'")
        if not 0.2 <= self.trim_hysteresis <= 1.0:
            raise ValueError("trim_hysteresis must be between 0.2 and 1.0")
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
            if f.name in ("db_path", "metrics_log"):
                cast = Path
            value = _env(f"MEMORY_{f.name.upper()}", None, cast)
            if value is not None:
                values[f.name] = value
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)

    @property
    def prompt_budget(self) -> int:
        return self.context_tokens - self.reply_reserve_tokens
