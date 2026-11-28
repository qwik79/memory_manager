"""SQLite persistence shared by every memory tier.

One database file holds sessions, hot entries, warm sections and the cold index.
SQLite gives us atomic multi-row transactions, crash safety, and correct locking
between threads *and* processes (WAL mode + busy timeout), which the earlier
per-file JSON layout could not.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .storage import default_db_path

SCHEMA_VERSION = 2  # v2 (additive): embeddings, compaction_log, request_log, session_settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id      TEXT PRIMARY KEY,
    project_name    TEXT NOT NULL DEFAULT '',
    pinned_summary  TEXT NOT NULL DEFAULT '',
    rolling_summary TEXT NOT NULL DEFAULT '',
    current_task    TEXT,
    memory_notes    TEXT NOT NULL DEFAULT '',
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS session_items (
    id          INTEGER PRIMARY KEY,
    session_id  TEXT NOT NULL,
    kind        TEXT NOT NULL,
    item_type   TEXT NOT NULL DEFAULT '',
    text        TEXT NOT NULL,
    position    INTEGER NOT NULL,
    created_at  REAL NOT NULL,
    UNIQUE (session_id, kind, text)
);

CREATE TABLE IF NOT EXISTS entries (
    seq             INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id        TEXT NOT NULL UNIQUE,
    session_id      TEXT NOT NULL,
    entry_type      TEXT NOT NULL,
    content         TEXT NOT NULL,
    created_at      REAL NOT NULL,
    context_ref     TEXT,
    tags            TEXT NOT NULL DEFAULT '[]',
    relevance_hint  REAL NOT NULL DEFAULT 1.0,
    compacted_at    REAL,
    section_id      TEXT
);
CREATE INDEX IF NOT EXISTS entries_by_session ON entries (session_id, compacted_at, seq);
CREATE INDEX IF NOT EXISTS entries_by_ref ON entries (session_id, context_ref);

CREATE TABLE IF NOT EXISTS warm_sections (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    section_id       TEXT NOT NULL UNIQUE,
    session_id       TEXT NOT NULL,
    section_name     TEXT NOT NULL,
    content          TEXT NOT NULL,
    source_entry_ids TEXT NOT NULL DEFAULT '[]',
    metadata         TEXT NOT NULL DEFAULT '{}',
    relations        TEXT NOT NULL DEFAULT '{}',
    created_at       REAL NOT NULL,
    indexed_at       REAL,
    schema_version   INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS warm_by_session ON warm_sections (session_id, id);
CREATE VIRTUAL TABLE IF NOT EXISTS warm_fts USING fts5 (
    section_name, content, session_id UNINDEXED,
    tokenize = 'unicode61 remove_diacritics 0'
);
CREATE VIRTUAL TABLE IF NOT EXISTS warm_vocab USING fts5vocab (warm_fts, 'row');

CREATE TABLE IF NOT EXISTS cold_chunks (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id          TEXT NOT NULL UNIQUE,
    session_id        TEXT NOT NULL,
    source_section_id TEXT,
    section_name      TEXT NOT NULL DEFAULT '',
    chunk_index       INTEGER NOT NULL DEFAULT 0,
    content           TEXT NOT NULL,
    tags              TEXT NOT NULL DEFAULT '[]',
    metadata          TEXT NOT NULL DEFAULT '{}',
    created_at        REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS cold_by_source ON cold_chunks (session_id, source_section_id);
CREATE VIRTUAL TABLE IF NOT EXISTS cold_fts USING fts5 (
    content, session_id UNINDEXED,
    tokenize = 'unicode61 remove_diacritics 0'
);
CREATE VIRTUAL TABLE IF NOT EXISTS cold_vocab USING fts5vocab (cold_fts, 'row');

CREATE TABLE IF NOT EXISTS embeddings (
    owner_kind  TEXT NOT NULL,
    owner_id    TEXT NOT NULL,
    session_id  TEXT NOT NULL,
    model       TEXT NOT NULL,
    dim         INTEGER NOT NULL,
    vector      BLOB NOT NULL,
    created_at  REAL NOT NULL,
    UNIQUE (owner_kind, owner_id)
);
CREATE INDEX IF NOT EXISTS embeddings_by_session ON embeddings (session_id, owner_kind, model);

CREATE TABLE IF NOT EXISTS compaction_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL,
    created_at      REAL NOT NULL,
    section_id      TEXT,
    entries         INTEGER NOT NULL,
    discarded       INTEGER NOT NULL,
    input_chars     INTEGER NOT NULL,
    discarded_chars INTEGER NOT NULL,
    summary_chars   INTEGER NOT NULL,
    summarizer      TEXT NOT NULL,
    fallback_used   INTEGER NOT NULL,
    duration_ms     REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS compaction_log_by_session ON compaction_log (session_id, id);

CREATE TABLE IF NOT EXISTS request_log (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id            TEXT NOT NULL,
    created_at            REAL NOT NULL,
    model                 TEXT,
    upstream              TEXT,
    context_tokens        INTEGER NOT NULL,
    client_messages       INTEGER NOT NULL,
    client_tokens         INTEGER NOT NULL,
    sent_history_tokens   INTEGER NOT NULL,
    dropped_messages      INTEGER NOT NULL,
    dropped_tokens        INTEGER NOT NULL,
    memory_tokens         INTEGER NOT NULL,
    retrieved             INTEGER NOT NULL,
    semantic_used         INTEGER NOT NULL,
    recorded_messages     INTEGER NOT NULL,
    est_prompt_tokens     INTEGER NOT NULL,
    actual_prompt_tokens  INTEGER,
    completion_tokens     INTEGER,
    cached_prompt_tokens  INTEGER,
    prepare_ms            REAL NOT NULL,
    upstream_ms           REAL,
    streamed              INTEGER NOT NULL,
    status                INTEGER
);
CREATE INDEX IF NOT EXISTS request_log_by_session ON request_log (session_id, id);
CREATE INDEX IF NOT EXISTS request_log_by_model ON request_log (model, id);

CREATE TABLE IF NOT EXISTS session_settings (
    session_id  TEXT NOT NULL,
    key         TEXT NOT NULL,
    value       TEXT NOT NULL,
    PRIMARY KEY (session_id, key)
);
"""


class MemoryDatabaseError(RuntimeError):
    """Raised when the memory database cannot be opened or used."""


class MemoryDatabase:
    """Thread-safe, multi-process-safe handle on the memory SQLite file.

    Each thread gets its own connection. ``transaction()`` takes SQLite's write
    lock up front (``BEGIN IMMEDIATE``) and may be nested; only the outermost
    block commits or rolls back.
    """

    def __init__(self, path: str | Path | None = None, busy_timeout_ms: int = 15_000):
        self.path = Path(path) if path else default_db_path()
        self.busy_timeout_ms = busy_timeout_ms
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._all_connections: list[sqlite3.Connection] = []
        self._registry_lock = threading.Lock()
        self._initialize()

    # -- connections -----------------------------------------------------
    @property
    def conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._connect()
            self._local.conn = conn
            self._local.depth = 0
        return conn

    def _connect(self) -> sqlite3.Connection:
        try:
            conn = sqlite3.connect(
                str(self.path),
                timeout=self.busy_timeout_ms / 1000,
                isolation_level=None,  # we manage transactions explicitly
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute(f"PRAGMA busy_timeout = {int(self.busy_timeout_ms)}")
            conn.execute("PRAGMA foreign_keys = ON")
            if str(self.path) != ":memory:":
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA synchronous = NORMAL")
        except sqlite3.DatabaseError as exc:
            raise MemoryDatabaseError(f"cannot open memory database at {self.path}: {exc}") from exc
        with self._registry_lock:
            self._all_connections.append(conn)
        return conn

    def _initialize(self) -> None:
        try:
            with self.transaction() as conn:
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                if version > SCHEMA_VERSION:
                    raise MemoryDatabaseError(
                        f"{self.path} uses schema v{version}; this library supports up to v{SCHEMA_VERSION}"
                    )
                for statement in _SCHEMA.split(";"):
                    if statement.strip():
                        conn.execute(statement)
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        except sqlite3.OperationalError as exc:
            if "fts5" in str(exc).lower():
                raise MemoryDatabaseError(
                    "this Python's SQLite build lacks FTS5, which the memory index requires"
                ) from exc
            raise MemoryDatabaseError(f"cannot initialise memory database at {self.path}: {exc}") from exc
        except sqlite3.DatabaseError as exc:
            raise MemoryDatabaseError(f"memory database at {self.path} is unreadable: {exc}") from exc

    # -- transactions ----------------------------------------------------
    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self.conn
        if self._local.depth:
            self._local.depth += 1
            try:
                yield conn
            finally:
                self._local.depth -= 1
            return
        conn.execute("BEGIN IMMEDIATE")
        self._local.depth = 1
        try:
            yield conn
        except BaseException:
            self._local.depth = 0
            conn.execute("ROLLBACK")
            raise
        else:
            self._local.depth = 0
            conn.execute("COMMIT")

    def close(self) -> None:
        with self._registry_lock:
            for conn in self._all_connections:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            self._all_connections.clear()
        self._local = threading.local()
