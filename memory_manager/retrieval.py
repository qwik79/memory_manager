"""Shared lexical relevance scoring for warm and cold retrieval.

FTS5 finds candidate rows; this module turns them into a bounded 0..1 relevance
so warm sections and cold chunks can be ranked against each other. Relevance is
IDF-weighted query coverage: the share of the query's informative terms that a
document contains, with rare terms counting more than common ones. Stopwords are
dropped and query terms the corpus has never seen are ignored, so a question
like "what did we decide about storage?" is judged on "decide" and "storage".
"""

from __future__ import annotations

import math
import sqlite3
import time

from .storage import tokenize


def idf(total_docs: int, doc_freq: int) -> float:
    """BM25-style inverse document frequency (always positive)."""
    return math.log((total_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)


def match_expression(terms: list[str]) -> str:
    """FTS5 query matching any of ``terms`` (terms are pre-tokenised, so safe to quote)."""
    return " OR ".join(f'"{term}"' for term in terms)


def document_frequencies(conn: sqlite3.Connection, vocab_table: str, terms: list[str]) -> dict[str, int]:
    if not terms:
        return {}
    placeholders = ",".join("?" for _ in terms)
    rows = conn.execute(f"SELECT term, doc FROM {vocab_table} WHERE term IN ({placeholders})", terms)
    return {row["term"]: row["doc"] for row in rows}


def coverage(terms: list[str], text: str, doc_freqs: dict[str, int], total_docs: int) -> float:
    """IDF-weighted fraction of known query terms present in ``text``."""
    known = [t for t in terms if doc_freqs.get(t)]
    if not known:
        return 0.0
    present = set(tokenize(text))
    weights = {t: idf(total_docs, doc_freqs[t]) for t in known}
    total = sum(weights.values())
    return sum(w for t, w in weights.items() if t in present) / total if total else 0.0


def recency(created_at: float | None, half_life_seconds: float = 7 * 86_400) -> float:
    """1.0 for brand-new records, halving every ``half_life_seconds``."""
    if not created_at:
        return 0.0
    age = max(0.0, time.time() - float(created_at))
    return 0.5 ** (age / half_life_seconds)


def blend(lexical: float, created_at: float | None) -> float:
    """Final relevance: lexical coverage, nudged up to 15% by recency."""
    return min(1.0, lexical * (0.85 + 0.15 * recency(created_at)))


def hybrid(lexical: float, semantic: float | None, weight: float = 0.6) -> float:
    """Combine lexical and semantic relevance; semantics can only raise a score.

    Exact keyword matches keep their lexical score, so adding embeddings never
    hides something lexical search would have found; semantic similarity adds
    recall for paraphrases ("decide" vs "Decision: ...").
    """
    if semantic is None or semantic <= lexical:
        return lexical
    return weight * semantic + (1.0 - weight) * lexical


def top_semantic(semantic: dict[str, float] | None, limit: int) -> list[str]:
    if not semantic:
        return []
    ranked = sorted(semantic.items(), key=lambda item: item[1], reverse=True)
    return [owner_id for owner_id, score in ranked[:limit] if score > 0]
