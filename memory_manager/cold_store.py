"""Tier 3: rebuildable long-term retrieval index over warm sections.

Warm sections are canonical; cold chunks are derived from them and can be
dropped and rebuilt at any time with ``TieredMemoryManager.index_warm_to_cold``.
The index uses SQLite FTS5 for candidate search. A vector-database adapter can
later implement the same public methods.
"""

from __future__ import annotations

import time
from typing import Any

from .db import MemoryDatabase
from .models import RetrievalResult, new_id
from .retrieval import blend, coverage, document_frequencies, hybrid, match_expression, top_semantic
from .storage import dumps, loads, query_terms, safe_id


class ColdStoreManager:
    """FTS5-backed cold index."""

    def __init__(self, database: MemoryDatabase):
        self.db = database

    def index_section(
        self,
        session_id: str,
        section_name: str,
        content: str,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        source_section_id: str | None = None,
        chunk_size: int = 300,
        chunk_overlap: int = 60,
    ) -> list[str]:
        """Chunk and index a section; return created chunk IDs."""
        session_id = safe_id(session_id)
        chunks = self._split_words(content, chunk_size, chunk_overlap)
        chunk_ids: list[str] = []
        now = time.time()
        with self.db.transaction() as conn:
            for index, chunk in enumerate(chunks):
                chunk_id = new_id("cold")
                cursor = conn.execute(
                    """INSERT INTO cold_chunks (chunk_id, session_id, source_section_id, section_name,
                           chunk_index, content, tags, metadata, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        chunk_id,
                        session_id,
                        source_section_id,
                        section_name,
                        index,
                        chunk,
                        dumps(tags or []),
                        dumps(metadata or {}),
                        now,
                    ),
                )
                conn.execute(
                    "INSERT INTO cold_fts (rowid, content, session_id) VALUES (?, ?, ?)",
                    (cursor.lastrowid, chunk, session_id),
                )
                chunk_ids.append(chunk_id)
        return chunk_ids

    def index_warm_section(self, section: dict[str, Any], tags: list[str] | None = None) -> list[str]:
        """Index a warm section record into cold storage."""
        metadata = dict(section.get("metadata", {}))
        metadata["source_entry_ids"] = section.get("source_entry_ids", [])
        return self.index_section(
            session_id=section.get("session_id", "default"),
            section_name=section.get("section_name", "warm_section"),
            content=section.get("content", ""),
            tags=tags or metadata.get("tags", []),
            metadata=metadata,
            source_section_id=section.get("section_id"),
        )

    def delete_chunks_for_source_section(self, session_id: str, source_section_id: str | None) -> int:
        """Delete indexed chunks that came from a specific warm section."""
        if not source_section_id:
            return 0
        session_id = safe_id(session_id)
        with self.db.transaction() as conn:
            ids = [
                row["id"]
                for row in conn.execute(
                    "SELECT id FROM cold_chunks WHERE session_id = ? AND source_section_id = ?",
                    (session_id, source_section_id),
                )
            ]
            for row_id in ids:
                conn.execute(
                    """DELETE FROM embeddings WHERE owner_kind = 'cold'
                       AND owner_id = (SELECT chunk_id FROM cold_chunks WHERE id = ?)""",
                    (row_id,),
                )
                conn.execute("DELETE FROM cold_fts WHERE rowid = ?", (row_id,))
                conn.execute("DELETE FROM cold_chunks WHERE id = ?", (row_id,))
        return len(ids)

    def clear_session(self, session_id: str) -> int:
        """Drop every cold chunk for a session (the index is rebuildable)."""
        session_id = safe_id(session_id)
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM embeddings WHERE owner_kind = 'cold' AND session_id = ?", (session_id,))
            conn.execute(
                "DELETE FROM cold_fts WHERE rowid IN (SELECT id FROM cold_chunks WHERE session_id = ?)",
                (session_id,),
            )
            cursor = conn.execute("DELETE FROM cold_chunks WHERE session_id = ?", (session_id,))
        return cursor.rowcount

    def retrieve(
        self,
        session_id: str,
        query: str,
        k: int = 10,
        tags_filter: list[str] | None = None,
        min_relevance: float = 0.2,
        semantic: dict[str, float] | None = None,
        semantic_weight: float = 0.6,
    ) -> list[RetrievalResult]:
        """Retrieve chunks by IDF-weighted term coverage, optionally blended with
        ``semantic`` scores (chunk_id -> 0..1)."""
        terms = query_terms(query)
        if (not terms and not semantic) or k <= 0:
            return []
        session_id = safe_id(session_id)
        conn = self.db.conn
        rows: dict[str, Any] = {}
        if terms:
            for row in conn.execute(
                """SELECT c.* FROM cold_fts f JOIN cold_chunks c ON c.id = f.rowid
                   WHERE cold_fts MATCH ? AND f.session_id = ?
                   ORDER BY bm25(cold_fts) LIMIT 500""",
                (match_expression(terms), session_id),
            ):
                rows[row["chunk_id"]] = row
        extra = [cid for cid in top_semantic(semantic, max(20, 4 * k)) if cid not in rows]
        if extra:
            placeholders = ",".join("?" for _ in extra)
            for row in conn.execute(
                f"SELECT * FROM cold_chunks WHERE session_id = ? AND chunk_id IN ({placeholders})",
                [session_id, *extra],
            ):
                rows[row["chunk_id"]] = row
        if not rows:
            return []
        total = conn.execute("SELECT COUNT(*) FROM cold_fts").fetchone()[0]
        freqs = document_frequencies(conn, "cold_vocab", terms)
        results: list[RetrievalResult] = []
        for row in rows.values():
            tags = loads(row["tags"], [])
            if tags_filter and tags_filter != ["all"] and not set(tags_filter) & set(tags):
                continue
            lexical = coverage(terms, row["content"], freqs, total) if terms else 0.0
            sem = semantic.get(row["chunk_id"]) if semantic else None
            score = blend(hybrid(lexical, sem, semantic_weight), row["created_at"])
            if score < min_relevance:
                continue
            metadata = {
                **loads(row["metadata"], {}),
                "tags": tags,
                "section_name": row["section_name"],
                "source_section_id": row["source_section_id"],
                "chunk_index": row["chunk_index"],
                "lexical": round(lexical, 4),
            }
            if sem is not None:
                metadata["semantic"] = round(sem, 4)
            results.append(
                RetrievalResult(
                    source=f"cold://{row['session_id']}/{row['chunk_id']}",
                    identifier=row["chunk_id"],
                    content=row["content"],
                    metadata=metadata,
                    relevance=score,
                )
            )
        return sorted(results, key=lambda r: r.relevance, reverse=True)[:k]

    @staticmethod
    def _split_words(text: str, chunk_size: int, overlap: int) -> list[str]:
        words = text.split()
        if not words:
            return []
        if len(words) <= chunk_size:
            return [text.strip()]  # keep line structure for short sections
        chunk_size = max(1, chunk_size)
        overlap = min(max(0, overlap), chunk_size - 1)
        step = chunk_size - overlap
        chunks = []
        for start in range(0, len(words), step):
            chunks.append(" ".join(words[start : start + chunk_size]))
            if start + chunk_size >= len(words):
                break
        return chunks
