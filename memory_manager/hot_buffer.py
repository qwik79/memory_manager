"""Tier 1: hot buffer of recent raw conversation entries.

Entries live in SQLite, so appends are O(1), survive restarts, and are safe to
write from several threads or processes. Compacted entries are retained as the
raw provenance behind warm sections until ``purge_compacted`` removes them.

Tags with special meaning during compaction:

* ``pin``     - never compacted automatically; always shown in recent context.
* ``archive`` - eligible for compaction even when among the most recent entries.
* ``discard`` - compacted without being summarized into warm memory.
"""

from __future__ import annotations

import time
from typing import Any

from .db import MemoryDatabase
from .models import MemoryEntry
from .storage import dumps, estimate_tokens, loads, safe_id

SPECIAL_TAGS = frozenset({"pin", "archive", "discard", "high-priority"})


def _row_to_entry(row: Any) -> dict[str, Any]:
    return {
        "entry_id": row["entry_id"],
        "session_id": row["session_id"],
        "entry_type": row["entry_type"],
        "content": row["content"],
        "created_at": row["created_at"],
        "context_ref": row["context_ref"],
        "tags": loads(row["tags"], []),
        "relevance_hint": row["relevance_hint"],
        "compacted_at": row["compacted_at"],
        "section_id": row["section_id"],
        "seq": row["seq"],
    }


class HotBufferManager:
    """SQLite-backed hot buffer for one session."""

    def __init__(self, session_id: str, database: MemoryDatabase):
        self.session_id = safe_id(session_id)
        self.db = database

    def append_entry(
        self,
        entry_type: str,
        content: str,
        context_ref: str | None = None,
        tags: list[str] | None = None,
        relevance_hint: float = 1.0,
    ) -> str:
        """Append an entry and return its ID."""
        entry = MemoryEntry.create(
            self.session_id,
            str(entry_type),
            str(content),
            context_ref=context_ref,
            tags=[str(t) for t in (tags or [])],
            relevance_hint=float(relevance_hint),
        )
        with self.db.transaction() as conn:
            conn.execute(
                """INSERT INTO entries (entry_id, session_id, entry_type, content, created_at,
                                        context_ref, tags, relevance_hint)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    entry.entry_id,
                    entry.session_id,
                    entry.entry_type,
                    entry.content,
                    entry.created_at,
                    entry.context_ref,
                    dumps(entry.tags),
                    entry.relevance_hint,
                ),
            )
        return entry.entry_id

    def get_entries(
        self,
        limit: int | None = 50,
        tags_filter: list[str] | None = None,
        context_ref: str | None = None,
        relevance_min: float = 0.0,
        include_compacted: bool = False,
    ) -> list[dict[str, Any]]:
        """Return the most recent matching entries, oldest first."""
        sql = "SELECT * FROM entries WHERE session_id = ?"
        params: list[Any] = [self.session_id]
        if not include_compacted:
            sql += " AND compacted_at IS NULL"
        if context_ref:
            sql += " AND context_ref = ?"
            params.append(context_ref)
        if relevance_min:
            sql += " AND relevance_hint >= ?"
            params.append(relevance_min)
        sql += " ORDER BY seq"
        entries = [_row_to_entry(row) for row in self.db.conn.execute(sql, params)]
        if tags_filter:
            wanted = set(tags_filter)
            entries = [e for e in entries if wanted & set(e["tags"])]
        if limit is None:
            return entries
        return entries[-limit:] if limit > 0 else []

    def get_entry(self, entry_id: str) -> dict[str, Any] | None:
        row = self.db.conn.execute(
            "SELECT * FROM entries WHERE session_id = ? AND entry_id = ?", (self.session_id, entry_id)
        ).fetchone()
        return _row_to_entry(row) if row else None

    def entries_by_refs(self, refs: list[str]) -> dict[str, str]:
        """Map each known ``context_ref`` (live or compacted) to its entry ID."""
        found: dict[str, str] = {}
        refs = [r for r in dict.fromkeys(refs) if r]
        for start in range(0, len(refs), 500):
            batch = refs[start : start + 500]
            placeholders = ",".join("?" for _ in batch)
            rows = self.db.conn.execute(
                f"""SELECT context_ref, entry_id FROM entries
                    WHERE session_id = ? AND context_ref IN ({placeholders}) ORDER BY seq""",
                [self.session_id, *batch],
            )
            for row in rows:
                found.setdefault(row["context_ref"], row["entry_id"])
        return found

    def compaction_candidates(self, keep_recent: int, limit: int) -> list[dict[str, Any]]:
        """Oldest live entries eligible for compaction.

        The newest ``keep_recent`` live entries stay hot (unless tagged
        ``archive``) and ``pin``-tagged entries are never selected.
        """
        live = self.get_entries(limit=None)
        protected = {e["entry_id"] for e in live[-keep_recent:]} if keep_recent > 0 else set()
        eligible = [
            e
            for e in live
            if "pin" not in e["tags"] and (e["entry_id"] not in protected or "archive" in e["tags"])
        ]
        return eligible[: max(0, limit)]

    def live_ids(self, entry_ids: list[str]) -> set[str]:
        """Subset of ``entry_ids`` that are still uncompacted."""
        if not entry_ids:
            return set()
        placeholders = ",".join("?" for _ in entry_ids)
        rows = self.db.conn.execute(
            f"""SELECT entry_id FROM entries WHERE session_id = ? AND compacted_at IS NULL
                AND entry_id IN ({placeholders})""",
            [self.session_id, *entry_ids],
        )
        return {row["entry_id"] for row in rows}

    def mark_compacted(self, entry_ids: list[str], section_id: str | None = None) -> int:
        """Mark entries as compacted into ``section_id``; return how many changed."""
        if not entry_ids:
            return 0
        now = time.time()
        changed = 0
        with self.db.transaction() as conn:
            for entry_id in entry_ids:
                cursor = conn.execute(
                    """UPDATE entries SET compacted_at = ?, section_id = ?
                       WHERE session_id = ? AND entry_id = ? AND compacted_at IS NULL""",
                    (now, section_id, self.session_id, entry_id),
                )
                changed += cursor.rowcount
        return changed

    def tag_entry(self, entry_id: str, tag: str) -> bool:
        """Attach a tag to an entry in this session."""
        tag = str(tag).strip()
        if not tag:
            return False
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT tags FROM entries WHERE session_id = ? AND entry_id = ?", (self.session_id, entry_id)
            ).fetchone()
            if row is None:
                return False
            tags = loads(row["tags"], [])
            if tag not in tags:
                tags.append(tag)
                conn.execute(
                    "UPDATE entries SET tags = ? WHERE session_id = ? AND entry_id = ?",
                    (dumps(tags), self.session_id, entry_id),
                )
        return True

    def purge_compacted(self, older_than_seconds: float = 0.0) -> int:
        """Delete raw entries that were compacted more than ``older_than_seconds`` ago."""
        cutoff = time.time() - max(0.0, older_than_seconds)
        with self.db.transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM entries WHERE session_id = ? AND compacted_at IS NOT NULL AND compacted_at <= ?",
                (self.session_id, cutoff),
            )
        return cursor.rowcount

    def get_size_estimate(self) -> tuple[int, int]:
        """Estimated tokens and UTF-8 bytes of live (uncompacted) entries."""
        content = "\n".join(e["content"] for e in self.get_entries(limit=None))
        return estimate_tokens(content), len(content.encode("utf-8"))
