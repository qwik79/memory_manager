# Tiered Memory Manager

A local-first, dependency-free memory layer that extends an LLM's context window
with hot, warm, and cold memory tiers. Standard library only (Python ≥ 3.10).

## Architecture

| Tier | Module | Purpose |
| --- | --- | --- |
| Tier 0 | `active_context.py` | Assemble the prompt: pinned goals, rolling summary, relevant memories, recent turns. |
| Tier 1 | `hot_buffer.py` | Recent raw conversation entries, kept verbatim. |
| Tier 2 | `warm_store.py` | Canonical summarized sections with provenance back to raw entries. |
| Tier 3 | `cold_store.py` | Rebuildable full-text index over warm sections for long-term retrieval. |

All tiers plus per-session state (goal, rolling summary, decisions, open
questions, current task) live in **one SQLite database**:

- default `~/.local/share/memory_manager/memory.sqlite3`
- override with `db_path=...`, `$MEMORY_MANAGER_DB`, or `$MEMORY_MANAGER_HOME`

SQLite gives atomic multi-step compaction, crash safety, and safe concurrent use
from many threads *and processes* (WAL mode). Several managers, including ones in
different processes, can share a database and even a session. Retrieval uses
SQLite FTS5 with IDF-weighted query coverage, so stopwords and punctuation don't
dominate. A vector-database adapter can later implement the same `ColdStoreManager`
methods.

## Quick example

```python
from memory_manager import TieredMemoryManager

manager = TieredMemoryManager(
    session_id="demo",
    project_name="Memory Manager",
    pinned_summary="Build a tiered context-extension system.",
)
manager.add_user_message("We need hot, warm, and cold memory tiers.")
manager.add_assistant_message(
    "Decision: warm storage is canonical; cold storage is rebuildable.",
    tags=["decision", "high-priority"],
)
context = manager.build_context_for_llm("What did we decide about warm storage?")
```

Re-creating a manager with the same `session_id` restores everything. Passing
`project_name` / `pinned_summary` again updates them; omitting them keeps the
stored values.

## How compaction works

`add_assistant_message()` evaluates a composite trigger after each exchange:
token pressure, semantic drift (if you pass `embed_fn(text) -> list[float]`),
structural seams ("tests passing", "moving on…"), and an unconditional hard
token limit. When it fires:

1. The **oldest** live entries are summarized into a warm section. The newest
   `keep_recent` entries (default 6) stay verbatim. On the hard limit, compaction
   repeats until the buffer fits, compacting even recent entries if it must.
2. The summary is folded into the session's **rolling summary**. Your
   `pinned_summary` (the goal) is never overwritten by compaction.
3. Decisions and next steps are merged into session state.
4. The new section is indexed into the cold tier (`auto_index=True`).

The result of the last evaluation is in `manager.last_offload_result`. You can
also call `compact_hot_to_warm()` yourself; pass `keep_recent=0` to compact
everything.

Entry tags that steer compaction (also settable by the model via the
`tag_memory_entry` tool):

| Tag | Effect |
| --- | --- |
| `pin` | Never compacted automatically; always shown in recent context. |
| `archive` | Compacted at the next opportunity, even if recent. |
| `discard` | Dropped at compaction without being summarized. |
| `high-priority` | Summarized with more detail by the heuristic summarizer. |

Raw entries are kept after compaction as provenance. Delete them with
`manager.hot_buffer.purge_compacted(older_than_seconds=...)`. If the cold index is
ever lost or you change chunking, `manager.rebuild_cold_index()` regenerates it
from the canonical warm tier.

### Summarizers

Without configuration, a deterministic `HeuristicSummarizer` produces a
role-labelled digest (`- user: …`, `- assistant: …`). To use a small local model
as the memory unit, pass an `OllamaSummarizer`. It requests JSON mode and forces
CPU inference (`num_gpu=0`) so the primary model keeps its VRAM:

```python
from memory_manager import OllamaSummarizer, TieredMemoryManager, TriggerConfig

manager = TieredMemoryManager(
    session_id="demo",
    summarizer=OllamaSummarizer(model="qwen2.5:1.5b"),
    trigger_config=TriggerConfig(context_size=8192),
)
```

Any summarizer's output, including malformed JSON from a small model, is
validated by `normalize_summary()`. If a summarizer raises or returns nothing
usable, compaction falls back to the heuristic summarizer. Failures in `embed_fn`
disable drift detection for that turn rather than breaking the chat.

## Wiring it into a local LLM app

1. Create one `TieredMemoryManager` per project/session.
2. Save the incoming message: `entry_id = manager.add_user_message(text)`.
3. Build the system prompt:
   `manager.build_context_for_llm(query=text, exclude_entry_ids=[entry_id])`.
   Excluding the current message avoids sending it twice.
4. Send the system prompt plus the user message to your model server.
5. Save the reply with `manager.add_assistant_message(reply)`. Compaction and
   indexing happen automatically.

Runnable examples (start the model server separately):

```bash
python examples/ollama_chat.py "What do we remember about storage?" --model qwen2.5:7b
python examples/lmstudio_chat.py "What do we remember about storage?" --model local-model
python examples/basic_flow.py   # no LLM server needed
```

`OllamaIntegration` also exposes `read_memory` / `tag_memory_entry` tool schemas
and `execute_tool()`, which validates arguments and returns error dicts instead
of raising.

## Development

```bash
python -m pytest
```

### Upgrading from 0.1

0.2 replaces the JSON-file tiers (`base_paths=`, `/dev/shm` hot files) with the
SQLite database. Constructor arguments after `pinned_summary` are now
keyword-only. `EvictionManager` / `maybe_offload()` were removed: they were
never wired in, and the tag rules above replace them. Old JSON data is not
migrated automatically.
