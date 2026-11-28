"""Framework-independent memory logic behind the proxy.

``MemoryService`` turns an incoming OpenAI-style request into a memory-augmented
one, records replies, logs per-request metrics, and answers ``/memory`` chat
commands. ``CompactionWorker`` runs compaction off the request path, so a slow
summarizer never delays a chat reply.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import metrics
from ..db import MemoryDatabase
from ..embeddings import Embedder, OpenAIEmbedder
from ..metrics import FOOTER_MARKER
from ..orchestrator import TieredMemoryManager
from ..session_store import SessionStore
from ..storage import clip, estimate_tokens, safe_id
from ..summarizer import HeuristicSummarizer, OllamaSummarizer, Summarizer
from ..trigger import TriggerConfig
from .config import ServerConfig
from .history import (
    clean_history,
    inject_into_last_user,
    inject_system,
    message_refs,
    message_text,
    message_tokens,
    next_ref,
    select_tail,
    split_system,
    strip_reasoning,
)

log = logging.getLogger(__name__)

HELP = f"""{FOOTER_MARKER} commands (answered by the memory proxy, never sent to the model)
- `/memory` or `/memory stats`: memory statistics for this session
- `/memory verbose on|off`: append a one-line memory summary to every reply
- `/memory search <query>`: search long-term memory
- `/memory goal <text>`: set the pinned project goal
- `/memory help`: this message"""


@dataclass
class PreparedChat:
    session_id: str
    model: str | None
    messages: list[dict[str, Any]]
    original_messages: list[dict[str, Any]]
    row: dict[str, Any] = field(default_factory=dict)
    verbose: bool = False
    footer: str = ""

    @property
    def dropped(self) -> int:
        return self.row.get("dropped_messages", 0)

    @property
    def memory_tokens(self) -> int:
        return self.row.get("memory_tokens", 0)


class MemoryService:
    def __init__(self, config: ServerConfig, database: MemoryDatabase | None = None):
        self.config = config
        self.db = database or MemoryDatabase(config.db_path)
        self.sessions = SessionStore(self.db)
        self.summarizer: Summarizer = (
            OllamaSummarizer(model=config.summarizer_model, endpoint=config.summarizer_url)
            if config.summarizer == "ollama"
            else HeuristicSummarizer()
        )
        self.embedder: Embedder | None = (
            OpenAIEmbedder(
                config.embed_url,
                model=config.embed_model,
                api_key=config.embed_api_key,
                query_prefix=config.embed_query_prefix,
                document_prefix=config.embed_document_prefix,
            )
            if config.embed_url
            else None
        )
        self._managers: dict[str, TieredMemoryManager] = {}
        self._compactors: dict[str, TieredMemoryManager] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._registry_lock = threading.Lock()
        self._cuts: OrderedDict[tuple[str, str], str] = OrderedDict()
        self._calibration: dict[str, float] = {}

    # -- managers --------------------------------------------------------
    def resolve_session(self, requested: str | None) -> str:
        return safe_id(requested or self.config.default_session)

    def _new_manager(self, session_id: str) -> TieredMemoryManager:
        return TieredMemoryManager(
            session_id,
            database=self.db,
            summarizer=self.summarizer,
            embedder=self.embedder,
            trigger_config=TriggerConfig(context_size=self.config.prompt_budget),
            keep_recent=self.config.keep_recent,
            max_context_tokens=self.config.prompt_budget,
            sync_session=True,
        )

    def manager(self, session_id: str) -> TieredMemoryManager:
        """Manager used on the request path (one per session)."""
        with self._registry_lock:
            if session_id not in self._managers:
                self._managers[session_id] = self._new_manager(session_id)
                self._locks[session_id] = threading.Lock()
            return self._managers[session_id]

    def _compactor(self, session_id: str) -> TieredMemoryManager:
        """Separate manager for the compaction worker, so request-path reads never
        race with a compaction mutating the same in-memory session object."""
        with self._registry_lock:
            if session_id not in self._compactors:
                self._compactors[session_id] = self._new_manager(session_id)
            return self._compactors[session_id]

    def lock(self, session_id: str) -> threading.Lock:
        self.manager(session_id)
        return self._locks[session_id]

    # -- per-session settings -------------------------------------------
    def get_setting(self, session_id: str, key: str) -> str | None:
        row = self.db.conn.execute(
            "SELECT value FROM session_settings WHERE session_id = ? AND key = ?", (session_id, key)
        ).fetchone()
        return row["value"] if row else None

    def set_setting(self, session_id: str, key: str, value: str) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO session_settings (session_id, key, value) VALUES (?, ?, ?)",
                (session_id, key, value),
            )

    def verbose_for(self, session_id: str, override: str | None = None) -> bool:
        if override is not None and override.strip():
            return override.strip().lower() in ("1", "true", "on", "yes", "footer")
        setting = self.get_setting(session_id, "verbose")
        return (setting or self.config.verbose) == "footer"

    # -- request path ----------------------------------------------------
    def token_ratio(self, model: str | None) -> float:
        if not self.config.calibrate_tokens:
            return 1.0
        return self._calibration.get(model or "", 1.0)

    def prepare(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        model: str | None = None,
        verbose_override: str | None = None,
    ) -> PreparedChat:
        """Record new client messages and build the augmented message list."""
        started = time.perf_counter()
        cleaned = clean_history(messages, self.config.strip_reasoning)
        manager = self.manager(session_id)
        with self.lock(session_id):
            manager.reload_session()
            recorded = self._ingest(manager, cleaned)

            system, conversation = split_system(cleaned)
            # Budgets are in estimate units; scale by the learned real/estimate ratio.
            budget = int(self.config.prompt_budget / self.token_ratio(model))
            memory_budget = int(budget * self.config.memory_share)
            system_tokens = sum(message_tokens(m) for m in system)
            tail_budget = max(0, budget - memory_budget - system_tokens)
            start = self._choose_cut(session_id, conversation, tail_budget)
            kept = conversation[start:]

            refs = message_refs(cleaned)
            known = manager.hot_buffer.entries_by_refs([r for r in refs if r])
            kept_ids = [known[r] for r in refs[len(system) + start :] if r and r in known]
            query = next((message_text(m) for m in reversed(conversation) if m.get("role") == "user"), "")
            stable, volatile, info = manager.build_context_parts(
                query=query, max_tokens=memory_budget, exclude_entry_ids=kept_ids
            )

        out_conversation = kept
        system_block = "\n\n---\n\n".join(p for p in (stable, volatile) if p)
        if self.config.memory_placement == "split" and volatile:
            injected = inject_into_last_user(kept, volatile)
            if injected is not None:
                out_conversation, system_block = injected, stable
        outgoing = [*inject_system(system, system_block), *out_conversation]

        row = {
            "session_id": session_id,
            "model": model,
            "upstream": self.config.upstream_url,
            "context_tokens": self.config.context_tokens,
            "client_messages": len(cleaned),
            "client_tokens": sum(message_tokens(m) for m in conversation),
            "sent_history_tokens": sum(message_tokens(m) for m in kept),
            "dropped_messages": start,
            "dropped_tokens": sum(message_tokens(m) for m in conversation[:start]),
            "memory_tokens": estimate_tokens(stable) + estimate_tokens(volatile),
            "retrieved": info.get("retrieved", 0),
            "semantic_used": int(bool(info.get("semantic"))),
            "recorded_messages": recorded,
            "est_prompt_tokens": sum(message_tokens(m) for m in outgoing),
            "prepare_ms": (time.perf_counter() - started) * 1000,
        }
        prepared = PreparedChat(session_id, model, outgoing, cleaned, row)
        prepared.verbose = self.verbose_for(session_id, verbose_override)
        if prepared.verbose:
            snapshot = metrics.session_metrics(self.db, session_id, include_requests=False)
            snapshot["last_request"] = metrics.request_view({**row, "actual_prompt_tokens": None})
            prepared.footer = metrics.footer(snapshot)
        return prepared

    def _choose_cut(self, session_id: str, conversation: list[dict[str, Any]], tail_budget: int) -> int:
        """Where verbatim history starts, moving the cut as rarely as possible.

        Once trimming starts, the previous cut is reused while the history after
        it still fits; when it no longer does, trim down to ``trim_hysteresis`` of
        the budget. Fewer cut moves means the upstream's prompt cache stays valid.
        """
        if not conversation:
            return 0
        tokens = [message_tokens(m) for m in conversation]
        suffix = [0] * (len(tokens) + 1)
        for i in range(len(tokens) - 1, -1, -1):
            suffix[i] = suffix[i + 1] + tokens[i]
        refs = message_refs(conversation)
        key = (session_id, refs[0] or f"len{len(conversation)}")
        if suffix[0] <= tail_budget:
            self._cuts.pop(key, None)
            return 0
        previous = self._cuts.get(key)
        if previous in refs:
            index = refs.index(previous)
            if conversation[index].get("role") == "user" and suffix[index] <= tail_budget:
                return index
        start = select_tail(conversation, int(tail_budget * self.config.trim_hysteresis))
        if refs[start]:
            self._cuts[key] = refs[start]
            self._cuts.move_to_end(key)
            while len(self._cuts) > 2048:
                self._cuts.popitem(last=False)
        return start

    def _ingest(self, manager: TieredMemoryManager, messages: list[dict[str, Any]]) -> int:
        refs = message_refs(messages)
        known = manager.hot_buffer.entries_by_refs([r for r in refs if r])
        recorded = 0
        for message, ref in zip(messages, refs):
            if ref and ref not in known:
                manager.hot_buffer.append_entry(
                    str(message["role"]), message_text(message).strip(), context_ref=ref
                )
                known[ref] = ref
                recorded += 1
        return recorded

    def clean_reply(self, text: str) -> str:
        text = (text or "").strip()
        return strip_reasoning(text).strip() if self.config.strip_reasoning else text

    def record_reply(self, prepared: PreparedChat, text: str) -> str | None:
        """Store the assistant reply under the fingerprint the client will resend."""
        text = self.clean_reply(text)
        if not text:
            return None
        manager = self.manager(prepared.session_id)
        ref = next_ref(prepared.original_messages, "assistant", text)
        with self.lock(prepared.session_id):
            if manager.hot_buffer.entries_by_refs([ref]):
                return None
            return manager.add_assistant_message(text, context_ref=ref, auto_compact=False)

    def log_request(
        self,
        prepared: PreparedChat,
        status: int | None,
        upstream_ms: float | None,
        streamed: bool,
        usage: dict[str, Any] | None = None,
        timings: dict[str, Any] | None = None,
    ) -> None:
        """Persist one request_log row and update token calibration."""
        usage = usage if isinstance(usage, dict) else {}
        timings = timings if isinstance(timings, dict) else {}
        actual = usage.get("prompt_tokens") if isinstance(usage.get("prompt_tokens"), int) else None
        completion = usage.get("completion_tokens") if isinstance(usage.get("completion_tokens"), int) else None
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        prompt_n, cache_n = timings.get("prompt_n"), timings.get("cache_n")
        if isinstance(prompt_n, int) and isinstance(cache_n, int):  # llama-server
            cached = cache_n
            actual = max(actual or 0, prompt_n + cache_n)
        row = {**prepared.row, "actual_prompt_tokens": actual, "completion_tokens": completion,
               "cached_prompt_tokens": cached if isinstance(cached, int) else None,
               "upstream_ms": upstream_ms, "streamed": int(streamed), "status": status,
               "created_at": time.time()}
        columns = ", ".join(row)
        placeholders = ", ".join("?" for _ in row)
        try:
            with self.db.transaction() as conn:
                conn.execute(f"INSERT INTO request_log ({columns}) VALUES ({placeholders})", list(row.values()))
        except Exception:
            log.exception("could not write request_log")
        if self.config.calibrate_tokens and actual and row["est_prompt_tokens"] and (status or 200) < 400:
            observed = max(0.5, min(2.5, actual / row["est_prompt_tokens"]))
            key = prepared.model or ""
            previous = self._calibration.get(key)
            self._calibration[key] = observed if previous is None else 0.7 * previous + 0.3 * observed

    # -- chat commands ---------------------------------------------------
    def handle_command(self, session_id: str, text: str) -> str:
        parts = text.strip().split(maxsplit=2)
        sub = parts[1].lower() if len(parts) > 1 else "stats"
        arg = parts[2].strip() if len(parts) > 2 else ""
        if sub in ("stats", "status", "metrics"):
            return metrics.report(self.metrics(session_id))
        if sub == "verbose":
            if arg.lower() not in ("on", "off"):
                state = "on" if self.verbose_for(session_id) else "off"
                return f"{FOOTER_MARKER} verbose is {state}. Use `/memory verbose on` or `/memory verbose off`."
            self.set_setting(session_id, "verbose", "footer" if arg.lower() == "on" else "off")
            return f"{FOOTER_MARKER} verbose {arg.lower()} for session `{session_id}`."
        if sub == "search":
            if not arg:
                return f"{FOOTER_MARKER} usage: `/memory search <query>`"
            results = self.manager(session_id).refresh_context(arg, 5)
            if not results:
                return f"{FOOTER_MARKER} nothing found for “{arg}”."
            lines = [f"{FOOTER_MARKER} top memories for “{arg}”:"]
            for r in results:
                lines.append(f"- ({r.relevance:.2f}, {r.source.split('://')[0]}) {clip(r.content, 240)}")
            return "\n".join(lines)
        if sub == "goal":
            if not arg:
                goal = self.manager(session_id).reload_session().pinned_summary or "(none)"
                return f"{FOOTER_MARKER} goal: {goal}"
            self.update_session(session_id, pinned_summary=arg)
            return f"{FOOTER_MARKER} goal set: {arg}"
        return HELP

    # -- compaction & metrics ------------------------------------------
    def compact(self, session_id: str) -> dict[str, Any]:
        """Evaluate the trigger and compact if needed (may be slow: runs the summarizer)."""
        compactor = self._compactor(session_id)
        result = compactor.evaluate_offload()
        if self.embedder:
            result["embeddings_backfilled"] = compactor.backfill_embeddings(limit=64)
        return result

    def metrics(self, session_id: str) -> dict[str, Any]:
        return metrics.session_metrics(self.db, session_id, self.config.context_tokens)

    def dump_metrics(self, path: Path, since: float) -> int:
        """Append one JSON line per session with requests since ``since``."""
        rows = self.db.conn.execute(
            "SELECT DISTINCT session_id FROM request_log WHERE created_at > ?", (since,)
        ).fetchall()
        if not rows:
            return 0
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(self.metrics(row["session_id"]), default=str) + "\n")
        return len(rows)

    def prune_request_log(self) -> int:
        cutoff = time.time() - self.config.request_log_retention_days * 86_400
        with self.db.transaction() as conn:
            return conn.execute("DELETE FROM request_log WHERE created_at < ?", (cutoff,)).rowcount

    # -- admin -----------------------------------------------------------
    def update_session(self, session_id: str, **changes: Any) -> dict[str, Any]:
        manager = self.manager(session_id)
        with self.lock(session_id), self.db.transaction():
            manager.reload_session()
            for key in ("project_name", "pinned_summary", "current_task", "memory_notes"):
                if changes.get(key) is not None:
                    setattr(manager.session, key, changes[key])
            for decision in changes.get("add_decisions") or []:
                if decision and not any(d["description"] == decision for d in manager.session.active_decisions):
                    manager.session.active_decisions.append({"type": "manual", "description": decision})
            for question in changes.get("add_open_questions") or []:
                if question and question not in manager.session.open_questions:
                    manager.session.open_questions.append(question)
            for question in changes.get("resolve_open_questions") or []:
                if question in manager.session.open_questions:
                    manager.session.open_questions.remove(question)
                    manager.session.completed_subtasks.append(question)
            manager.save_session()
        return self.describe(session_id)

    def describe(self, session_id: str) -> dict[str, Any]:
        manager = self.manager(session_id)
        session = manager.reload_session()
        return {
            "session": {
                "session_id": session.session_id,
                "project_name": session.project_name,
                "pinned_summary": session.pinned_summary,
                "rolling_summary": session.rolling_summary,
                "current_task": session.current_task,
                "memory_notes": session.memory_notes,
                "active_decisions": session.active_decisions,
                "open_questions": session.open_questions,
                "completed_subtasks": session.completed_subtasks,
            },
            "stats": manager.stats(),
            "settings": {"verbose": "on" if self.verbose_for(session_id) else "off"},
        }

    def close(self) -> None:
        self.db.close()


class CompactionWorker:
    """Single background task that compacts sessions after replies are recorded.

    Requests for a session that is already queued are coalesced. Compaction is
    transactional, so cancelling mid-way (e.g. on shutdown) loses nothing; the
    next recorded reply schedules it again.
    """

    def __init__(self, service: MemoryService):
        self.service = service
        self._queue: asyncio.Queue[str] | None = None
        self._pending: set[str] = set()
        self._task: asyncio.Task[None] | None = None
        self.last_results: dict[str, dict[str, Any]] = {}

    def start(self) -> None:
        self._queue = asyncio.Queue()
        self._task = asyncio.create_task(self._run(), name="memory-compaction")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def schedule(self, session_id: str) -> None:
        if self._queue is None or session_id in self._pending:
            return
        self._pending.add(session_id)
        self._queue.put_nowait(session_id)

    async def join(self) -> None:
        """Wait until every scheduled compaction has finished."""
        if self._queue is not None:
            await self._queue.join()

    async def _run(self) -> None:
        assert self._queue is not None
        while True:
            session_id = await self._queue.get()
            self._pending.discard(session_id)
            try:
                self.last_results[session_id] = await asyncio.to_thread(self.service.compact, session_id)
            except Exception:
                log.exception("background compaction failed for session %s", session_id)
            finally:
                self._queue.task_done()


class MetricsReporter:
    """Periodically appends metric snapshots to a JSONL file and prunes old logs."""

    def __init__(self, service: MemoryService, path: Path | None, interval: float):
        self.service = service
        self.path = path
        self.interval = max(5.0, interval)
        self._task: asyncio.Task[None] | None = None
        self._last = time.time()

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="memory-metrics")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        await self.flush()

    async def flush(self) -> int:
        written = 0
        if self.path:
            since, self._last = self._last, time.time()
            try:
                written = await asyncio.to_thread(self.service.dump_metrics, self.path, since)
            except Exception:
                log.exception("could not write metrics snapshot")
        return written

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self.interval)
            await self.flush()
            try:
                await asyncio.to_thread(self.service.prune_request_log)
            except Exception:
                log.exception("could not prune request_log")
