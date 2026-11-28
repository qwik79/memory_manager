"""Effectiveness and diagnostic metrics computed from the memory database.

Raw data is cheap to collect and lives in two tables:

* ``compaction_log`` - one row per compaction (written by the library);
* ``request_log``    - one row per proxied chat request (written by the server).

Everything here is derived on demand, so collecting costs one INSERT per
request/compaction and nothing is computed unless someone asks.

Glossary (all "tokens" are estimates unless the upstream reported usage):

* context fill      - prompt tokens sent / model context window.
* displaced         - share of the client's conversation history that was not
                      sent verbatim (trimmed) and was represented by memory instead.
* compression       - client history tokens / (history tokens sent + memory tokens):
                      how many tokens of conversation each sent token stands for.
* session reach     - all raw conversation recorded in the session, in context
                      windows: how much material memory can draw on.
* compaction ratio  - raw characters summarized / summary characters.
* discarded         - entries dropped via the ``discard`` tag (not summarized).
* semantic-assisted - requests where embeddings raised at least one recalled
                      memory above its lexical score.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from typing import Any

from .db import MemoryDatabase
from .storage import estimate_tokens, safe_id

FOOTER_MARKER = "⟦memory_manager⟧"


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or not denominator:
        return None
    return numerator / denominator


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    if len(values) < 20:
        return max(values)
    return statistics.quantiles(values, n=20)[-1]


def _round(value: Any, digits: int = 3) -> Any:
    return round(value, digits) if isinstance(value, float) else value


def storage_metrics(db: MemoryDatabase, session_id: str) -> dict[str, Any]:
    conn = db.conn
    sid = safe_id(session_id)

    def one(sql: str) -> Any:
        return conn.execute(sql, (sid,)).fetchone()[0]

    live_chars = one("SELECT COALESCE(SUM(LENGTH(content)),0) FROM entries WHERE session_id=? AND compacted_at IS NULL")
    raw_chars = one("SELECT COALESCE(SUM(LENGTH(content)),0) FROM entries WHERE session_id=?")
    db_bytes = None
    try:
        db_bytes = sum(os.path.getsize(f"{db.path}{suffix}") for suffix in ("", "-wal") if os.path.exists(f"{db.path}{suffix}"))
    except OSError:
        pass
    return {
        "hot_live_entries": one("SELECT COUNT(*) FROM entries WHERE session_id=? AND compacted_at IS NULL"),
        "hot_live_tokens": estimate_tokens("x" * live_chars),
        "raw_entries_total": one("SELECT COUNT(*) FROM entries WHERE session_id=?"),
        "raw_tokens_total": estimate_tokens("x" * raw_chars),
        "warm_sections": one("SELECT COUNT(*) FROM warm_sections WHERE session_id=?"),
        "warm_tokens": estimate_tokens(
            "x" * one("SELECT COALESCE(SUM(LENGTH(content)),0) FROM warm_sections WHERE session_id=?")
        ),
        "cold_chunks": one("SELECT COUNT(*) FROM cold_chunks WHERE session_id=?"),
        "embeddings": one("SELECT COUNT(*) FROM embeddings WHERE session_id=?"),
        "database_bytes": db_bytes,
    }


def compaction_metrics(db: MemoryDatabase, session_id: str | None = None) -> dict[str, Any]:
    where, params = ("WHERE session_id = ?", (safe_id(session_id),)) if session_id else ("", ())
    row = db.conn.execute(
        f"""SELECT COUNT(*) n, COALESCE(SUM(entries),0) entries, COALESCE(SUM(discarded),0) discarded,
                   COALESCE(SUM(input_chars),0) input_chars, COALESCE(SUM(discarded_chars),0) discarded_chars,
                   COALESCE(SUM(summary_chars),0) summary_chars, COALESCE(SUM(fallback_used),0) fallbacks,
                   AVG(duration_ms) avg_ms
            FROM compaction_log {where}""",
        params,
    ).fetchone()
    return {
        "compactions": row["n"],
        "entries_compacted": row["entries"],
        "entries_discarded": row["discarded"],
        "discarded_tokens": estimate_tokens("x" * row["discarded_chars"]),
        "input_tokens": estimate_tokens("x" * row["input_chars"]),
        "summary_tokens": estimate_tokens("x" * row["summary_chars"]),
        "compaction_ratio": _round(_ratio(row["input_chars"], row["summary_chars"]), 2),
        "summarizer_fallback_rate": _round(_ratio(row["fallbacks"], row["n"])),
        "avg_compaction_ms": _round(row["avg_ms"], 1),
    }


def _request_summary(rows: list[Any]) -> dict[str, Any]:
    if not rows:
        return {"requests": 0}

    def prompt_tokens(r: Any) -> int:
        return r["actual_prompt_tokens"] or r["est_prompt_tokens"]

    fills = [prompt_tokens(r) / r["context_tokens"] for r in rows if r["context_tokens"]]
    client = sum(r["client_tokens"] for r in rows)
    dropped = sum(r["dropped_tokens"] for r in rows)
    sent = sum(r["sent_history_tokens"] + r["memory_tokens"] for r in rows)
    accuracy = [r["actual_prompt_tokens"] / r["est_prompt_tokens"] for r in rows
                if r["actual_prompt_tokens"] and r["est_prompt_tokens"]]
    cached = [(r["cached_prompt_tokens"], r["actual_prompt_tokens"]) for r in rows
              if r["cached_prompt_tokens"] is not None and r["actual_prompt_tokens"]]
    prepare = [r["prepare_ms"] for r in rows]
    upstream = [r["upstream_ms"] for r in rows if r["upstream_ms"] is not None]
    return {
        "requests": len(rows),
        "trimmed_requests": sum(1 for r in rows if r["dropped_messages"]),
        "avg_context_fill": _round(statistics.fmean(fills)) if fills else None,
        "max_context_fill": _round(max(fills)) if fills else None,
        "displaced": _round(_ratio(dropped, client)),
        "compression": _round(_ratio(client, sent), 2),
        "avg_memory_tokens": _round(statistics.fmean(r["memory_tokens"] for r in rows), 1),
        "retrieval_rate": _round(sum(1 for r in rows if r["retrieved"]) / len(rows)),
        "avg_retrieved": _round(statistics.fmean(r["retrieved"] for r in rows), 2),
        "semantic_rate": _round(sum(1 for r in rows if r["semantic_used"]) / len(rows)),
        "token_estimate_ratio": _round(statistics.fmean(accuracy)) if accuracy else None,
        "kv_cache_reuse": _round(sum(c for c, _ in cached) / sum(a for _, a in cached)) if cached else None,
        "avg_prepare_ms": _round(statistics.fmean(prepare), 1),
        "p95_prepare_ms": _round(_p95(prepare), 1),
        "avg_upstream_ms": _round(statistics.fmean(upstream), 1) if upstream else None,
        "error_rate": _round(sum(1 for r in rows if (r["status"] or 0) >= 400) / len(rows)),
    }


def session_metrics(
    db: MemoryDatabase, session_id: str, context_tokens: int | None = None, include_requests: bool = True
) -> dict[str, Any]:
    """Everything about one session: storage, compaction, requests, and the last request.

    ``include_requests=False`` skips the per-session request aggregation (cheap
    enough to compute on every reply for the verbose footer).
    """
    sid = safe_id(session_id)
    if include_requests:
        rows = db.conn.execute("SELECT * FROM request_log WHERE session_id = ? ORDER BY id", (sid,)).fetchall()
    else:
        rows = db.conn.execute(
            "SELECT * FROM request_log WHERE session_id = ? ORDER BY id DESC LIMIT 1", (sid,)
        ).fetchall()
    storage = storage_metrics(db, sid)
    last = dict(rows[-1]) if rows else None
    window = context_tokens or (last["context_tokens"] if last else None)
    out: dict[str, Any] = {
        "session_id": sid,
        "generated_at": time.time(),
        "storage": storage,
        "compaction": compaction_metrics(db, sid),
        "requests": _request_summary(rows) if include_requests else {},
        "session_reach_windows": _round(_ratio(storage["raw_tokens_total"], window), 2),
    }
    if last:
        out["last_request"] = request_view(last)
    return out


def request_view(last: dict[str, Any]) -> dict[str, Any]:
    """Derived metrics for one request_log row (or a not-yet-logged equivalent dict)."""
    prompt = last.get("actual_prompt_tokens") or last["est_prompt_tokens"]
    return {
        "model": last["model"],
        "context_tokens": last["context_tokens"],
        "prompt_tokens": prompt,
        "prompt_tokens_reported": last.get("actual_prompt_tokens") is not None,
        "context_fill": _round(_ratio(prompt, last["context_tokens"])),
        "client_messages": last["client_messages"],
        "client_tokens": last["client_tokens"],
        "dropped_messages": last["dropped_messages"],
        "displaced": _round(_ratio(last["dropped_tokens"], last["client_tokens"])),
        "memory_tokens": last["memory_tokens"],
        "memory_share": _round(_ratio(last["memory_tokens"], last["est_prompt_tokens"])),
        "compression": _round(
            _ratio(last["client_tokens"], last["sent_history_tokens"] + last["memory_tokens"]), 2
        ),
        "retrieved": last["retrieved"],
        "semantic_used": bool(last["semantic_used"]),
        "prepare_ms": _round(last["prepare_ms"], 1),
        "kv_cache_reuse": _round(_ratio(last.get("cached_prompt_tokens"), last.get("actual_prompt_tokens"))),
    }


def model_metrics(db: MemoryDatabase, since: float | None = None) -> dict[str, dict[str, Any]]:
    """Request metrics grouped by model: which models/configurations benefit most."""
    sql = "SELECT * FROM request_log"
    params: tuple[Any, ...] = ()
    if since:
        sql += " WHERE created_at >= ?"
        params = (since,)
    groups: dict[str, list[Any]] = {}
    for row in db.conn.execute(sql + " ORDER BY id", params):
        key = f"{row['model'] or 'unknown'} @ {row['context_tokens']}"
        groups.setdefault(key, []).append(row)
    out = {}
    for key, rows in groups.items():
        summary = _request_summary(rows)
        summary["sessions"] = len({r["session_id"] for r in rows})
        out[key] = summary
    return out


# -- presentation ---------------------------------------------------------
def _k(tokens: float | None) -> str:
    if tokens is None:
        return "?"
    return f"{tokens / 1000:.1f}k" if tokens >= 1000 else str(int(tokens))


def _pct(value: float | None) -> str:
    return "?" if value is None else f"{value * 100:.0f}%"


def footer(metrics: dict[str, Any]) -> str:
    """One-line summary appended to replies when verbose mode is on."""
    last = metrics.get("last_request") or {}
    storage = metrics["storage"]
    comp = metrics["compaction"]
    parts = [
        f"context {_pct(last.get('context_fill'))} ({_k(last.get('prompt_tokens'))}/{_k(last.get('context_tokens'))})",
    ]
    if last.get("dropped_messages"):
        parts.append(
            f"history {_k(last.get('client_tokens'))}→sent as {_k(last.get('client_tokens', 0) / (last.get('compression') or 1))}"
            f" ({last.get('compression')}×, {last['dropped_messages']} msgs displaced)"
        )
    if last.get("retrieved"):
        parts.append(f"recalled {last['retrieved']}{' (semantic)' if last.get('semantic_used') else ''}")
    parts.append(f"hot {storage['hot_live_entries']} · warm {storage['warm_sections']} · cold {storage['cold_chunks']}")
    if comp.get("compaction_ratio"):
        parts.append(f"compaction {comp['compaction_ratio']}:1")
    if metrics.get("session_reach_windows"):
        parts.append(f"reach {metrics['session_reach_windows']}× window")
    if last.get("prepare_ms") is not None:
        parts.append(f"+{last['prepare_ms']:.0f}ms")
    return f"\n\n---\n{FOOTER_MARKER} " + " · ".join(parts)


def report(metrics: dict[str, Any]) -> str:
    """Multi-line, human-readable session report (markdown-friendly)."""
    s, c, r = metrics["storage"], metrics["compaction"], metrics["requests"]
    last = metrics.get("last_request") or {}
    lines = [f"{FOOTER_MARKER} session `{metrics['session_id']}`", ""]
    if last:
        lines += [
            "**Last request**",
            f"- context window: {_pct(last['context_fill'])} filled ({_k(last['prompt_tokens'])} of "
            f"{_k(last['context_tokens'])} tokens{'' if last['prompt_tokens_reported'] else ', estimated'})",
            f"- conversation history: {_k(last['client_tokens'])} tokens in {last['client_messages']} messages; "
            f"{last['dropped_messages']} messages ({_pct(last['displaced'])}) displaced by memory",
            f"- memory block: {_k(last['memory_tokens'])} tokens ({_pct(last['memory_share'])} of prompt), "
            f"{last['retrieved']} memories recalled{' (semantic search contributed)' if last['semantic_used'] else ''}",
            f"- compression: {last['compression']}× · overhead {last['prepare_ms']} ms"
            + (f" · KV cache reuse {_pct(last['kv_cache_reuse'])}" if last.get("kv_cache_reuse") is not None else ""),
            "",
        ]
    lines += [
        "**Storage**",
        f"- hot: {s['hot_live_entries']} live entries ({_k(s['hot_live_tokens'])} tokens)",
        f"- raw recorded: {s['raw_entries_total']} entries ({_k(s['raw_tokens_total'])} tokens"
        + (f", {metrics['session_reach_windows']}× the context window)" if metrics.get("session_reach_windows") else ")"),
        f"- warm: {s['warm_sections']} sections ({_k(s['warm_tokens'])} tokens) · cold: {s['cold_chunks']} chunks"
        f" · vectors: {s['embeddings']}",
        "",
        "**Compaction**",
        f"- {c['compactions']} runs, {c['entries_compacted']} entries → ratio {c['compaction_ratio'] or '–'}:1, "
        f"avg {c['avg_compaction_ms'] or '–'} ms, summarizer fallback {_pct(c['summarizer_fallback_rate'])}",
        f"- discarded: {c['entries_discarded']} entries ({_k(c['discarded_tokens'])} tokens)",
    ]
    if r.get("requests"):
        lines += [
            "",
            f"**Session totals** ({r['requests']} requests)",
            f"- avg context fill {_pct(r['avg_context_fill'])} (max {_pct(r['max_context_fill'])}); "
            f"{r['trimmed_requests']} requests trimmed; {_pct(r['displaced'])} of history displaced overall",
            f"- compression {r['compression']}×; retrieval on {_pct(r['retrieval_rate'])} of requests "
            f"(semantic-assisted on {_pct(r['semantic_rate'])})",
            f"- overhead avg {r['avg_prepare_ms']} ms (p95 {r['p95_prepare_ms']} ms)"
            + (f"; token estimate × {r['token_estimate_ratio']}" if r.get("token_estimate_ratio") else "")
            + (f"; KV cache reuse {_pct(r['kv_cache_reuse'])}" if r.get("kv_cache_reuse") is not None else ""),
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """``memory-manager-report``: offline report from a memory database."""
    parser = argparse.ArgumentParser(prog="memory-manager-report", description=__doc__.splitlines()[0])
    parser.add_argument("--db", help="database path (default: $MEMORY_MANAGER_DB or ~/.local/share/...)")
    parser.add_argument("--session", help="report one session (default: per-model summary)")
    parser.add_argument("--days", type=float, help="only requests from the last N days (per-model view)")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)
    db = MemoryDatabase(args.db)
    if args.session:
        data = session_metrics(db, args.session)
        print(json.dumps(data, indent=2) if args.json else report(data))
        return
    since = time.time() - args.days * 86_400 if args.days else None
    data = {"models": model_metrics(db, since), "compaction": compaction_metrics(db)}
    if args.json:
        print(json.dumps(data, indent=2))
        return
    if not data["models"]:
        print("no proxied requests recorded yet")
    for key, m in sorted(data["models"].items(), key=lambda kv: -kv[1]["requests"]):
        print(f"{key}: {m['requests']} requests / {m['sessions']} sessions")
        print(f"  context fill {_pct(m['avg_context_fill'])} · trimmed {m['trimmed_requests']} · "
              f"displaced {_pct(m['displaced'])} · compression {m['compression']}×")
        print(f"  retrieval {_pct(m['retrieval_rate'])} (semantic {_pct(m['semantic_rate'])}) · "
              f"overhead {m['avg_prepare_ms']} ms (p95 {m['p95_prepare_ms']}) · "
              f"token est × {m['token_estimate_ratio'] or '–'} · KV reuse {_pct(m['kv_cache_reuse'])} · "
              f"errors {_pct(m['error_rate'])}")
    c = data["compaction"]
    print(f"compaction: {c['compactions']} runs, ratio {c['compaction_ratio'] or '–'}:1, "
          f"fallback {_pct(c['summarizer_fallback_rate'])}", file=sys.stdout)


if __name__ == "__main__":
    main()
