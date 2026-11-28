"""Tier 2: durable, canonical store of compacted memory sections."""

from __future__ import annotations

import time
from typing import Any

from .db import MemoryDatabase
from .models import RetrievalResult, WarmSection, new_id
from .retrieval import blend, coverage, document_frequencies, hybrid, match_expression, recency, top_semantic
from .storage import dumps, loads, query_terms, safe_id


def _row_to_section(row: Any) -> dict[str, Any]:
    return {
        "section_id": row["section_id"],
        "session_id": row["session_id"],
        "section_name": row["section_name"],
        "content": row["content"],
        "source_entry_ids": loads(row["source_entry_ids"], []),
        "metadata": loads(row["metadata"], {}),
        "relations": loads(row["relations"], {"parent_ids": [], "child_ids": [], "related_ids": []}),
        "created_at": row["created_at"],
        "indexed_at": row["indexed_at"],
        "schema_version": row["schema_version"],
    }


class WarmStoreManager:
    """SQLite-backed canonical store for summarized memory sections."""

    def __init__(self, database: MemoryDatabase):
        self.db = database

    def store_section(
        self,
        session_id: str,
        section_name: str,
        content: str,
        metadata: dict[str, Any] | None = None,
        source_entry_ids: list[str] | None = None,
        relations: dict[str, list[str]] | None = None,
    ) -> str:
        """Store a compacted section and return its section ID."""
        section = WarmSection(
            section_id=new_id("warm"),
            session_id=safe_id(session_id),
            section_name=str(section_name),
            content=str(content),
            metadata=metadata or {},
            source_entry_ids=source_entry_ids or [],
        )
        if relations:
            section.relations.update(relations)
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO warm_sections (section_id, session_id, section_name, content,
                       source_entry_ids, metadata, relations, created_at, schema_version)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    section.section_id,
                    section.session_id,
                    section.section_name,
                    section.content,
                    dumps(section.source_entry_ids),
                    dumps(section.metadata),
                    dumps(section.relations),
                    section.created_at,
                    section.schema_version,
                ),
            )
            conn.execute(
                "INSERT INTO warm_fts (rowid, section_name, content, session_id) VALUES (?, ?, ?, ?)",
                (cursor.lastrowid, section.section_name, section.content, section.session_id),
            )
        return section.section_id

    def get_section(self, session_id: str, section_id: str) -> dict[str, Any] | None:
        row = self.db.conn.execute(
            "SELECT * FROM warm_sections WHERE session_id = ? AND section_id = ?",
            (safe_id(session_id), section_id),
        ).fetchone()
        return _row_to_section(row) if row else None

    def list_sections(self, session_id: str, include_indexed: bool = True) -> list[dict[str, Any]]:
        """List a session's sections, oldest first."""
        sql = "SELECT * FROM warm_sections WHERE session_id = ?"
        if not include_indexed:
            sql += " AND indexed_at IS NULL"
        rows = self.db.conn.execute(sql + " ORDER BY id", (safe_id(session_id),))
        return [_row_to_section(row) for row in rows]

    def mark_indexed(self, session_id: str, section_id: str) -> bool:
        with self.db.transaction() as conn:
            cursor = conn.execute(
                "UPDATE warm_sections SET indexed_at = ? WHERE session_id = ? AND section_id = ?",
                (time.time(), safe_id(session_id), section_id),
            )
        return cursor.rowcount > 0

    def retrieve_sections(
        self,
        session_id: str,
        query: str = "",
        k: int = 5,
        relevance_threshold: float = 0.2,
        semantic: dict[str, float] | None = None,
        semantic_weight: float = 0.6,
    ) -> list[RetrievalResult]:
        """Retrieve sections by IDF-weighted term coverage, optionally blended with
        ``semantic`` scores (section_id -> 0..1). With no query, return recent sections."""
        session_id = safe_id(session_id)
        if k <= 0:
            return []
        terms = query_terms(query)
        if not terms and not semantic:
            if query.strip():
                return []
            sections = self.list_sections(session_id)[-k:]
            return [self._result(s, 0.5 * recency(s["created_at"])) for s in reversed(sections)]

        conn = self.db.conn
        rows: dict[str, Any] = {}
        if terms:
            for row in conn.execute(
                """SELECT w.* FROM warm_fts f JOIN warm_sections w ON w.id = f.rowid
                   WHERE warm_fts MATCH ? AND f.session_id = ?
                   ORDER BY bm25(warm_fts) LIMIT 200""",
                (match_expression(terms), session_id),
            ):
                rows[row["section_id"]] = row
        extra = [sid for sid in top_semantic(semantic, max(20, 4 * k)) if sid not in rows]
        if extra:
            placeholders = ",".join("?" for _ in extra)
            for row in conn.execute(
                f"SELECT * FROM warm_sections WHERE session_id = ? AND section_id IN ({placeholders})",
                [session_id, *extra],
            ):
                rows[row["section_id"]] = row
        if not rows:
            return []
        total = conn.execute("SELECT COUNT(*) FROM warm_fts").fetchone()[0]
        freqs = document_frequencies(conn, "warm_vocab", terms)
        results = []
        for row in rows.values():
            section = _row_to_section(row)
            text = f"{section['section_name']} {section['content']}"
            lexical = coverage(terms, text, freqs, total) if terms else 0.0
            sem = semantic.get(section["section_id"]) if semantic else None
            score = blend(hybrid(lexical, sem, semantic_weight), section["created_at"])
            if score >= relevance_threshold:
                result = self._result(section, score)
                result.metadata["lexical"] = round(lexical, 4)
                if sem is not None:
                    result.metadata["semantic"] = round(sem, 4)
                results.append(result)
        return sorted(results, key=lambda r: r.relevance, reverse=True)[:k]

    @staticmethod
    def _result(section: dict[str, Any], relevance: float) -> RetrievalResult:
        return RetrievalResult(
            source=f"warm://{section['session_id']}/{section['section_id']}",
            identifier=section["section_id"],
            content=section["content"],
            metadata={
                **section["metadata"],
                "section_name": section["section_name"],
                "source_section_id": section["section_id"],
            },
            relevance=relevance,
        )
