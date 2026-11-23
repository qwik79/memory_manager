"""Framework-independent memory logic behind the proxy.

``MemoryService`` turns an incoming OpenAI-style request into a memory-augmented
one and records replies. ``CompactionWorker`` runs compaction off the request
path, so a slow summarizer never delays a chat reply.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from dataclasses import dataclass, field
from typing import Any

from ..db import MemoryDatabase
from ..orchestrator import TieredMemoryManager
from ..session_store import SessionStore
from ..storage import estimate_tokens, safe_id
from ..summarizer import HeuristicSummarizer, OllamaSummarizer, Summarizer
from ..trigger import TriggerConfig
from .config import ServerConfig
from .history import (
    inject_system,
    message_refs,
    message_text,
    message_tokens,
    next_ref,
    select_tail,
    split_system,
)

log = logging.getLogger(__name__)


@dataclass
class PreparedChat:
    session_id: str
    messages: list[dict[str, Any]]
    original_messages: list[dict[str, Any]]
    recorded: int = 0
    dropped: int = 0
    memory_tokens: int = 0
    info: dict[str, Any] = field(default_factory=dict)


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
        self._managers: dict[str, TieredMemoryManager] = {}
        self._compactors: dict[str, TieredMemoryManager] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._registry_lock = threading.Lock()

    # -- managers --------------------------------------------------------
    def resolve_session(self, requested: str | None) -> str:
        return safe_id(requested or self.config.default_session)

    def _new_manager(self, session_id: str) -> TieredMemoryManager:
        return TieredMemoryManager(
            session_id,
            database=self.db,
            summarizer=self.summarizer,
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

    # -- request path ----------------------------------------------------
    def prepare(self, session_id: str, messages: list[dict[str, Any]]) -> PreparedChat:
        """Record new client messages and build the augmented message list."""
        manager = self.manager(session_id)
        with self.lock(session_id):
            manager.reload_session()
            recorded = self._ingest(manager, messages)

            system, conversation = split_system(messages)
            system_tokens = sum(message_tokens(m) for m in system)
            memory_budget = int(self.config.prompt_budget * self.config.memory_share)
            tail_budget = max(0, self.config.prompt_budget - memory_budget - system_tokens)
            start = select_tail(conversation, tail_budget)
            kept = conversation[start:]

            refs = message_refs(messages)
            known = manager.hot_buffer.entries_by_refs([r for r in refs if r])
            kept_refs = refs[len(system) + start :]
            kept_ids = [known[r] for r in kept_refs if r and r in known]

            query = next(
                (message_text(m) for m in reversed(conversation) if m.get("role") == "user"), ""
            )
            memory_block = manager.build_context_for_llm(
                query=query, max_tokens=memory_budget, exclude_entry_ids=kept_ids
            )
        return PreparedChat(
            session_id=session_id,
            messages=[*inject_system(system, memory_block), *kept],
            original_messages=messages,
            recorded=recorded,
            dropped=start,
            memory_tokens=estimate_tokens(memory_block),
        )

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

    def record_reply(self, prepared: PreparedChat, text: str) -> str | None:
        """Store the assistant reply under the fingerprint the client will resend."""
        text = (text or "").strip()
        if not text:
            return None
        manager = self.manager(prepared.session_id)
        ref = next_ref(prepared.original_messages, "assistant", text)
        with self.lock(prepared.session_id):
            if manager.hot_buffer.entries_by_refs([ref]):
                return None
            return manager.add_assistant_message(text, context_ref=ref, auto_compact=False)

    # -- compaction ------------------------------------------------------
    def compact(self, session_id: str) -> dict[str, Any]:
        """Evaluate the trigger and compact if needed (may be slow: runs the summarizer)."""
        return self._compactor(session_id).evaluate_offload()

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
