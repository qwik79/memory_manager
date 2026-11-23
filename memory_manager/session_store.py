"""Durable storage for per-session pinned state (goals, decisions, open questions)."""

from __future__ import annotations

import time

from .db import MemoryDatabase
from .models import MemorySession
from .storage import safe_id

MAX_DECISIONS = 100
MAX_OPEN_QUESTIONS = 50
MAX_COMPLETED = 100


class SessionStore:
    def __init__(self, database: MemoryDatabase):
        self.db = database

    def load(self, session_id: str) -> MemorySession | None:
        session_id = safe_id(session_id)
        conn = self.db.conn
        row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if row is None:
            return None
        session = MemorySession(
            session_id=session_id,
            project_name=row["project_name"],
            pinned_summary=row["pinned_summary"],
            rolling_summary=row["rolling_summary"],
            current_task=row["current_task"],
            memory_notes=row["memory_notes"],
        )
        items = conn.execute(
            "SELECT kind, item_type, text FROM session_items WHERE session_id = ? ORDER BY position, id",
            (session_id,),
        )
        for item in items:
            if item["kind"] == "decision":
                session.active_decisions.append({"type": item["item_type"], "description": item["text"]})
            elif item["kind"] == "open_question":
                session.open_questions.append(item["text"])
            elif item["kind"] == "completed_subtask":
                session.completed_subtasks.append(item["text"])
        return session

    def list_sessions(self) -> list[dict[str, object]]:
        rows = self.db.conn.execute(
            "SELECT session_id, project_name, updated_at FROM sessions ORDER BY updated_at DESC"
        )
        return [dict(row) for row in rows]

    def save(self, session: MemorySession) -> None:
        """Persist the full session state atomically (last writer wins)."""
        now = time.time()
        session.active_decisions = session.active_decisions[-MAX_DECISIONS:]
        session.open_questions = session.open_questions[-MAX_OPEN_QUESTIONS:]
        session.completed_subtasks = session.completed_subtasks[-MAX_COMPLETED:]
        with self.db.transaction() as conn:
            conn.execute(
                """INSERT INTO sessions (session_id, project_name, pinned_summary, rolling_summary,
                       current_task, memory_notes, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (session_id) DO UPDATE SET
                       project_name = excluded.project_name,
                       pinned_summary = excluded.pinned_summary,
                       rolling_summary = excluded.rolling_summary,
                       current_task = excluded.current_task,
                       memory_notes = excluded.memory_notes,
                       updated_at = excluded.updated_at""",
                (
                    session.session_id,
                    session.project_name,
                    session.pinned_summary,
                    session.rolling_summary,
                    session.current_task,
                    session.memory_notes,
                    now,
                    now,
                ),
            )
            conn.execute("DELETE FROM session_items WHERE session_id = ?", (session.session_id,))
            rows = [
                ("decision", str(d.get("type", "general")), str(d.get("description", "")))
                for d in session.active_decisions
            ]
            rows += [("open_question", "", str(q)) for q in session.open_questions]
            rows += [("completed_subtask", "", str(t)) for t in session.completed_subtasks]
            for position, (kind, item_type, text) in enumerate(rows):
                if text.strip():
                    conn.execute(
                        """INSERT OR IGNORE INTO session_items
                               (session_id, kind, item_type, text, position, created_at)
                           VALUES (?, ?, ?, ?, ?, ?)""",
                        (session.session_id, kind, item_type, text, position, now),
                    )
