"""Main orchestrator for the tiered memory manager."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Iterable

from .active_context import ActiveContext, ContextItem  # noqa: F401  (ContextItem re-exported)
from .cold_store import ColdStoreManager
from .db import MemoryDatabase
from .embeddings import Embedder, FunctionEmbedder, SemanticScale, VectorStore
from .hot_buffer import HotBufferManager
from .models import MemorySession, RetrievalResult
from .session_store import SessionStore
from .storage import estimate_tokens, safe_id
from .summarizer import HeuristicSummarizer, Summarizer, normalize_summary
from .trigger import Embedding, EmbedFn, OffloadTrigger, TriggerConfig
from .warm_store import WarmStoreManager

log = logging.getLogger(__name__)


class TieredMemoryManager:
    """Coordinates active, hot, warm, and cold memory tiers for one session.

    All state lives in one SQLite database (``db_path``, or ``$MEMORY_MANAGER_DB``,
    or ``~/.local/share/memory_manager/memory.sqlite3``). Several managers - in
    the same or different processes - may share a database and even a session.

    ``pinned_summary`` is the user-owned goal and is never overwritten by
    compaction; distilled conversation state goes to ``session.rolling_summary``.
    Passing ``project_name``/``pinned_summary`` for an existing session updates
    them; omitting them keeps the stored values.

    Set ``sync_session=True`` when other writers (processes, a background
    compactor) may change this session's state: compaction then re-reads the
    stored session inside its transaction before merging, instead of saving
    this instance's possibly stale copy. Direct, unsaved edits to
    ``self.session`` are discarded in that mode, so use the setter methods.

    Pass an ``embedder`` (e.g. ``OpenAIEmbedder``) for semantic retrieval and
    drift detection; ``embed_fn(text) -> vector`` is still accepted as a
    shorthand. Embedding failures never break a call: retrieval falls back to
    lexical search and missing vectors are filled in by ``backfill_embeddings``.
    """

    def __init__(
        self,
        session_id: str,
        project_name: str = "",
        pinned_summary: str = "",
        *,
        db_path: str | Path | None = None,
        database: MemoryDatabase | None = None,
        summarizer: Summarizer | None = None,
        trigger_config: TriggerConfig | None = None,
        embed_fn: EmbedFn | None = None,
        embedder: Embedder | None = None,
        semantic_weight: float = 0.6,
        semantic_scale: SemanticScale | None = None,
        keep_recent: int = 6,
        compaction_batch: int = 40,
        auto_index: bool = True,
        max_rolling_chars: int = 6000,
        max_context_tokens: int = 32_000,
        sync_session: bool = False,
    ):
        self.db = database or MemoryDatabase(db_path)
        self.sessions = SessionStore(self.db)
        sid = safe_id(session_id)
        loaded = self.sessions.load(sid)
        self.session = loaded or MemorySession(session_id=sid)
        changed = loaded is None
        if project_name and project_name != self.session.project_name:
            self.session.project_name = project_name
            changed = True
        if pinned_summary and pinned_summary != self.session.pinned_summary:
            self.session.pinned_summary = pinned_summary
            changed = True
        if changed:
            self.sessions.save(self.session)
        self.sync_session = sync_session

        self.active_context = ActiveContext(self.session, max_tokens=max_context_tokens)
        self.hot_buffer = HotBufferManager(sid, self.db)
        self.warm_store = WarmStoreManager(self.db)
        self.cold_store = ColdStoreManager(self.db)
        self.summarizer: Summarizer = summarizer or HeuristicSummarizer()
        self.offload_trigger = OffloadTrigger(trigger_config)
        self.embedder: Embedder | None = embedder or (FunctionEmbedder(embed_fn) if embed_fn else None)
        self.embed_fn: EmbedFn | None = (lambda text: self.embedder.embed([text])[0]) if self.embedder else None
        self.vectors = VectorStore(self.db)
        self.semantic_weight = semantic_weight
        self.semantic_scale = semantic_scale or SemanticScale()
        self.last_retrieval: dict[str, Any] = {}
        self.keep_recent = max(0, keep_recent)
        self.compaction_batch = max(1, compaction_batch)
        self.auto_index = auto_index
        self.max_rolling_chars = max_rolling_chars
        self.pinned_embedding: Embedding | None = None
        self._refresh_embedding()
        self.last_offload_result: dict[str, Any] | None = None

    @property
    def session_id(self) -> str:
        return self.session.session_id

    # -- recording -------------------------------------------------------
    def add_user_message(self, content: str, context_ref: str | None = None, tags: list[str] | None = None) -> str:
        return self.hot_buffer.append_entry("user", content, context_ref=context_ref, tags=tags)

    def add_assistant_message(
        self,
        content: str,
        tags: list[str] | None = None,
        context_ref: str | None = None,
        auto_compact: bool = True,
    ) -> str:
        """Record a reply; by default evaluate the offload trigger and compact if it fires."""
        entry_id = self.hot_buffer.append_entry("assistant", content, context_ref=context_ref, tags=tags)
        if auto_compact:
            self.last_offload_result = self.evaluate_offload()
        return entry_id

    # -- pinned session state ------------------------------------------
    def save_session(self) -> None:
        """Persist ``self.session`` (call after mutating it directly)."""
        self.sessions.save(self.session)

    def reload_session(self) -> MemorySession:
        """Re-read session state written by other managers/processes."""
        loaded = self.sessions.load(self.session_id)
        if loaded:
            for field in vars(loaded):
                setattr(self.session, field, getattr(loaded, field))
        return self.session

    def add_decision(self, description: str, decision_type: str = "general") -> None:
        description = str(description).strip()
        if description and not any(d.get("description") == description for d in self.session.active_decisions):
            self.session.active_decisions.append({"type": decision_type, "description": description})
            self.save_session()

    def set_current_task(self, task: str | None) -> None:
        self.session.current_task = task
        self.save_session()

    def set_pinned_summary(self, text: str) -> None:
        self.session.pinned_summary = text
        self.save_session()
        self._refresh_embedding()

    def add_open_question(self, text: str) -> None:
        text = str(text).strip()
        if text and text not in self.session.open_questions:
            self.session.open_questions.append(text)
            self.save_session()

    def resolve_open_question(self, text: str) -> bool:
        if text in self.session.open_questions:
            self.session.open_questions.remove(text)
            self.session.completed_subtasks.append(text)
            self.save_session()
            return True
        return False

    # -- compaction ------------------------------------------------------
    def compact_hot_to_warm(
        self,
        section_name: str = "session_summary",
        limit: int | None = None,
        keep_recent: int | None = None,
    ) -> str | None:
        """Summarize the oldest live hot entries into a warm section.

        The newest ``keep_recent`` entries (default: the manager's setting) stay
        hot so the model keeps verbatim recent context; pass ``keep_recent=0`` to
        compact everything. Returns the new section ID, or ``None`` when nothing
        was summarized.
        """
        section_id, _ = self._compact(section_name, limit, keep_recent)
        return section_id

    def _compact(
        self, section_name: str, limit: int | None, keep_recent: int | None
    ) -> tuple[str | None, int]:
        keep = self.keep_recent if keep_recent is None else max(0, keep_recent)
        candidates = self.hot_buffer.compaction_candidates(keep, limit or self.compaction_batch)
        if not candidates:
            return None, 0
        started = time.perf_counter()
        discard_ids = [e["entry_id"] for e in candidates if "discard" in e["tags"]]
        keep_entries = [e for e in candidates if "discard" not in e["tags"]]
        summary, fallback_used = self._summarize(keep_entries) if keep_entries else (None, False)

        all_ids = [e["entry_id"] for e in candidates]
        section_id: str | None = None
        with self.db.transaction():
            if self.hot_buffer.live_ids(all_ids) != set(all_ids):
                # Another manager compacted some of these concurrently; let it win.
                return None, 0
            if self.sync_session:
                self.reload_session()
            if summary and summary["summary"]:
                section_id = self.warm_store.store_section(
                    self.session_id,
                    section_name,
                    summary["summary"],
                    metadata={
                        "summary_confidence": summary["confidence"],
                        "decisions": summary["decisions"],
                        "facts": summary["facts"],
                        "next_steps": summary["next_steps"],
                        "tier": summary["tier"],
                        "notes_for_core": summary["notes_for_core"],
                        "summarizer": type(self.summarizer).__name__,
                    },
                    source_entry_ids=[e["entry_id"] for e in keep_entries],
                )
                self._apply_distillation(summary)
                self.save_session()
            changed = self.hot_buffer.mark_compacted([e["entry_id"] for e in keep_entries], section_id)
            changed += self.hot_buffer.mark_compacted(discard_ids, None)
            if changed:
                self._log_compaction(
                    section_id, keep_entries, [e for e in candidates if "discard" in e["tags"]],
                    summary["summary"] if summary else "", fallback_used, started,
                )
        if section_id:
            self._refresh_embedding()
            if self.auto_index:
                self._index_section(section_id)
        return section_id, changed

    def _log_compaction(
        self,
        section_id: str | None,
        kept: list[dict[str, Any]],
        discarded: list[dict[str, Any]],
        summary_text: str,
        fallback_used: bool,
        started: float,
    ) -> None:
        self.db.conn.execute(
            """INSERT INTO compaction_log (session_id, created_at, section_id, entries, discarded,
                   input_chars, discarded_chars, summary_chars, summarizer, fallback_used, duration_ms)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                self.session_id,
                time.time(),
                section_id,
                len(kept),
                len(discarded),
                sum(len(e["content"]) for e in kept),
                sum(len(e["content"]) for e in discarded),
                len(summary_text),
                type(self.summarizer).__name__,
                int(fallback_used),
                (time.perf_counter() - started) * 1000,
            ),
        )

    def _summarize(self, entries: list[dict[str, Any]]) -> tuple[dict[str, Any], bool]:
        context = {
            "current_task": self.session.current_task,
            "pinned_summary": self.session.pinned_summary,
            "previous_summary": self.session.rolling_summary,
        }
        try:
            result = normalize_summary(self.summarizer.summarize_entries(entries, context))
        except Exception:
            log.exception("summarizer failed; using heuristic fallback")
            result = {"summary": ""}
        # Summarizers that fall back internally (OllamaSummarizer) report it via ``last_fallback``.
        fallback_used = bool(getattr(self.summarizer, "last_fallback", False))
        if not result.get("summary"):
            result = normalize_summary(HeuristicSummarizer().summarize_entries(entries, context))
            fallback_used = not isinstance(self.summarizer, HeuristicSummarizer)
        return result, fallback_used

    def evaluate_offload(self) -> dict[str, Any]:
        """Evaluate the composite trigger and compact automatically when it fires.

        On the hard token limit, compaction repeats until the live buffer is back
        under it; if only the protected recent entries remain and it is still over,
        they are compacted too (pinned entries are never touched).
        """
        result = self._evaluate_trigger()
        section_ids: list[str] = []
        if result["should_offload"]:
            hard = self.offload_trigger.config.token_hard_pct
            for _ in range(50):
                section_id, changed = self._compact("session_summary", None, None)
                if section_id:
                    section_ids.append(section_id)
                if not changed or self._live_token_pct() < hard:
                    break
            if self._live_token_pct() >= hard:
                section_id, _ = self._compact("session_summary", None, 0)
                if section_id:
                    section_ids.append(section_id)
        result["warm_section_ids"] = section_ids
        result["warm_section_id"] = section_ids[-1] if section_ids else None
        return result

    def _evaluate_trigger(self) -> dict[str, Any]:
        entries = self.hot_buffer.get_entries(limit=None)
        return dict(self.offload_trigger.evaluate(entries, self.pinned_embedding, self.embed_fn))

    def _live_token_pct(self) -> float:
        tokens, _ = self.hot_buffer.get_size_estimate()
        return tokens / self.offload_trigger.config.context_size

    # -- indexing & retrieval -------------------------------------------
    def index_warm_to_cold(self, include_indexed: bool = False) -> list[str]:
        """Index warm sections into the cold tier (``include_indexed`` re-indexes all)."""
        created: list[str] = []
        for section in self.warm_store.list_sections(self.session_id, include_indexed=include_indexed):
            created.extend(self._index_section(section["section_id"], section))
        return created

    def rebuild_cold_index(self) -> list[str]:
        """Drop and rebuild this session's cold index from canonical warm sections."""
        self.cold_store.clear_session(self.session_id)
        return self.index_warm_to_cold(include_indexed=True)

    def _index_section(self, section_id: str, section: dict[str, Any] | None = None) -> list[str]:
        section = section or self.warm_store.get_section(self.session_id, section_id)
        if not section:
            return []
        with self.db.transaction():
            self.cold_store.delete_chunks_for_source_section(self.session_id, section_id)
            chunk_ids = self.cold_store.index_warm_section(section)
            self.warm_store.mark_indexed(self.session_id, section_id)
        if self.embedder:
            items = [("warm", section_id, section["content"])]
            if chunk_ids:
                placeholders = ",".join("?" for _ in chunk_ids)
                rows = self.db.conn.execute(
                    f"SELECT chunk_id, content FROM cold_chunks WHERE chunk_id IN ({placeholders})", chunk_ids
                )
                items += [("cold", row["chunk_id"], row["content"]) for row in rows]
            self._embed_items(items)
        return chunk_ids

    def _embed_items(self, items: list[tuple[str, str, str]]) -> int:
        """Embed and store (kind, owner_id, text) items; return how many were stored."""
        if not (self.embedder and items):
            return 0
        try:
            vectors = self.embedder.embed([text for _, _, text in items], kind="document")
        except Exception:
            log.warning("embedding failed; vectors will be backfilled later", exc_info=True)
            return 0
        stored = 0
        for (kind, owner_id, _), vector in zip(items, vectors):
            try:
                self.vectors.put(kind, owner_id, self.session_id, self.embedder.model, vector)
                stored += 1
            except ValueError:
                log.warning("skipping invalid embedding for %s %s", kind, owner_id)
        return stored

    def backfill_embeddings(self, limit: int = 64) -> int:
        """Embed up to ``limit`` sections/chunks that have no vector for the current model.

        Covers indexing that happened while the embedding server was down, data
        created before embeddings were enabled, and switching embedding models.
        """
        if not self.embedder:
            return 0
        return self._embed_items(self.vectors.missing(self.session_id, self.embedder.model, limit))

    def refresh_context(self, query: str, k: int = 8) -> list[RetrievalResult]:
        """Retrieve relevant warm and cold memories, one result per warm section."""
        warm_sem, cold_sem = self._semantic_scores(query)
        warm = self.warm_store.retrieve_sections(
            self.session_id, query=query, k=k, semantic=warm_sem, semantic_weight=self.semantic_weight
        )
        cold = self.cold_store.retrieve(
            self.session_id, query=query, k=k * 2, semantic=cold_sem, semantic_weight=self.semantic_weight
        )
        best: dict[str, RetrievalResult] = {}
        for result in [*warm, *cold]:
            key = result.metadata.get("source_section_id") or result.identifier or result.source
            current = best.get(key)
            # Prefer the focused cold chunk over a whole warm section on near-ties.
            bonus = 0.02 if result.source.startswith("cold://") else 0.0
            if current is None or result.relevance + bonus > current.relevance:
                best[key] = result
        results = sorted(best.values(), key=lambda r: r.relevance, reverse=True)[:k]
        self.last_retrieval.update(
            count=len(results),
            semantic_hits=sum(1 for r in results if r.metadata.get("semantic", 0) > r.metadata.get("lexical", 0)),
        )
        return results

    def _semantic_scores(self, query: str) -> tuple[dict[str, float] | None, dict[str, float] | None]:
        self.last_retrieval = {"semantic": False}
        if not (self.embedder and query.strip()):
            return None, None
        try:
            query_vector = self.embedder.embed([query], kind="query")[0]
            model = self.embedder.model
            scores = []
            for kind in ("warm", "cold"):
                sims = self.vectors.similarities(kind, self.session_id, model, query_vector)
                scale = self.semantic_scale.scorer(list(sims.values()))
                scores.append({owner: scale(sim) for owner, sim in sims.items()} or None)
        except Exception as exc:
            log.warning("semantic retrieval unavailable; using lexical only", exc_info=True)
            self.last_retrieval["error"] = type(exc).__name__
            return None, None
        self.last_retrieval["semantic"] = True
        return scores[0], scores[1]

    def build_context_for_llm(
        self,
        query: str = "",
        max_tokens: int | None = None,
        exclude_entry_ids: Iterable[str] = (),
        recent_limit: int = 20,
    ) -> str:
        """Build a prompt-ready memory block under a token budget.

        Pass the ID of the message you are about to send in ``exclude_entry_ids``
        so it is not duplicated in both the system prompt and the user turn.
        """
        pinned, volatile, _ = self.build_context_parts(query, max_tokens, exclude_entry_ids, recent_limit)
        return "\n\n---\n\n".join(p for p in (pinned, volatile) if p)

    def build_context_parts(
        self,
        query: str = "",
        max_tokens: int | None = None,
        exclude_entry_ids: Iterable[str] = (),
        recent_limit: int = 20,
    ) -> tuple[str, str, dict[str, Any]]:
        """Like ``build_context_for_llm`` but returns ``(stable, volatile, info)``.

        The stable part changes only when session state changes (compaction,
        edits); the volatile part (recalled memories, recent turns) changes every
        turn. ``info`` reports what went in, for metrics.
        """
        excluded = set(exclude_entry_ids)
        live = [e for e in self.hot_buffer.get_entries(limit=None) if e["entry_id"] not in excluded]
        recent_ids = {e["entry_id"] for e in live[-recent_limit:]}
        recent = [
            self._format_hot_entry(e) for e in live if e["entry_id"] in recent_ids or "pin" in e["tags"]
        ]
        rolling = self.session.rolling_summary
        retrieved = [
            self._format_retrieval_result(r)
            for r in (self.refresh_context(query, k=6) if query else [])
            if r.content.strip() not in rolling  # already shown in the pinned summary
        ]
        pinned, volatile, counts = self.active_context.assemble_parts(recent, retrieved, max_tokens=max_tokens)
        # "semantic" = at least one recalled memory scored higher semantically than lexically,
        # i.e. embeddings actually contributed something lexical search would have missed or ranked lower.
        info = {**counts, "semantic": bool(query and counts["retrieved"] and self.last_retrieval.get("semantic_hits"))}
        return pinned, volatile, info

    # -- internals -------------------------------------------------------
    def _apply_distillation(self, summary: dict[str, Any]) -> None:
        s = self.session
        s.rolling_summary = self._merge_rolling(s.rolling_summary, summary)
        for decision in summary["decisions"]:
            if not any(d.get("description") == decision for d in s.active_decisions):
                s.active_decisions.append({"type": "distilled", "description": decision})
        if summary["notes_for_core"]:
            s.memory_notes = summary["notes_for_core"]
        for step in summary["next_steps"]:
            if step not in s.open_questions:
                s.open_questions.append(step)

    def _merge_rolling(self, previous: str, summary: dict[str, Any]) -> str:
        merged = summary["state"] or "\n".join(p for p in (previous, summary["summary"]) if p)
        if len(merged) <= self.max_rolling_chars:
            return merged
        lines = merged.splitlines()
        while lines and len("\n".join(lines)) > self.max_rolling_chars - 30:
            lines.pop(0)
        tail = "\n".join(lines) or merged[-(self.max_rolling_chars - 30):]
        return "…[earlier summary in warm memory]…\n" + tail

    def _refresh_embedding(self) -> None:
        anchor = self.session.rolling_summary or self.session.pinned_summary
        if not (self.embed_fn and anchor):
            self.pinned_embedding = None
            return
        try:
            self.pinned_embedding = self.embed_fn(anchor)
        except Exception:
            log.warning("embed_fn failed; semantic drift disabled until next refresh", exc_info=True)
            self.pinned_embedding = None

    @staticmethod
    def _format_hot_entry(entry: dict[str, Any]) -> str:
        meta = ["tier=hot", f"id={entry.get('entry_id', '')}", f"type={entry.get('entry_type', '')}"]
        if entry.get("tags"):
            meta.append(f"tags={','.join(entry['tags'])}")
        return f"[Memory {' '.join(meta)}]\n{entry.get('content', '')}"

    @staticmethod
    def _format_retrieval_result(result: RetrievalResult) -> str:
        meta = [f"source={result.source}", f"id={result.identifier or ''}", f"relevance={result.relevance:.3f}"]
        if result.metadata.get("section_name"):
            meta.append(f"section={result.metadata['section_name']}")
        if result.metadata.get("tags"):
            meta.append(f"tags={','.join(result.metadata['tags'])}")
        return f"[Memory {' '.join(meta)}]\n{result.content}"

    def stats(self) -> dict[str, Any]:
        """Lightweight counters for monitoring."""
        tokens, size = self.hot_buffer.get_size_estimate()
        conn = self.db.conn
        sid = self.session_id
        count = lambda sql: conn.execute(sql, (sid,)).fetchone()[0]  # noqa: E731
        return {
            "session_id": sid,
            "live_entries": count("SELECT COUNT(*) FROM entries WHERE session_id=? AND compacted_at IS NULL"),
            "compacted_entries": count("SELECT COUNT(*) FROM entries WHERE session_id=? AND compacted_at IS NOT NULL"),
            "warm_sections": count("SELECT COUNT(*) FROM warm_sections WHERE session_id=?"),
            "cold_chunks": count("SELECT COUNT(*) FROM cold_chunks WHERE session_id=?"),
            "embeddings": count("SELECT COUNT(*) FROM embeddings WHERE session_id=?"),
            "compacted_raw_chars": count(
                "SELECT COALESCE(SUM(LENGTH(content)),0) FROM entries WHERE session_id=? AND compacted_at IS NOT NULL"
            ),
            "warm_chars": count("SELECT COALESCE(SUM(LENGTH(content)),0) FROM warm_sections WHERE session_id=?"),
            "live_tokens_estimate": tokens,
            "live_bytes": size,
            "rolling_summary_tokens": estimate_tokens(self.session.rolling_summary),
        }
