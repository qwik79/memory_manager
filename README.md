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

## Memory proxy server

`memory-manager-server` is an OpenAI-compatible proxy that adds memory to any
local model server: Ollama, LM Studio, llama.cpp, vLLM, or anything else with
`/v1/chat/completions`. Point your chat client (Open WebUI, Continue, scripts,
the `openai` SDK) at the proxy instead of the model server.

```bash
pip install -e ".[server]"
memory-manager-server --upstream-url http://127.0.0.1:11434/v1 --context-tokens 8192
# clients now use http://127.0.0.1:8484/v1
```

For each chat request the proxy:

1. records user/assistant messages it hasn't seen. Clients resend the whole
   history each time, so messages are fingerprinted and stored once;
2. keeps as much recent client history as fits the budget
   (`context-tokens - reply-reserve-tokens`), cutting only at user turns so tool
   calls stay intact. The rest is dropped;
3. merges a memory block (goal, rolling summary, relevant long-term memories,
   and any not-yet-compacted turns that were dropped) into the system message.
   The memory block takes up to `--memory-share` of the budget (default 35%);
4. forwards the request upstream (streaming supported) and records the reply;
5. compacts in a background worker, so a slow summarizer never delays replies.

Short chats are passed through almost unchanged. Long chats keep working past
the model's context window, because older turns are replaced by memory.

| Request detail | Effect |
| --- | --- |
| `X-Memory-Session: <id>` header | Selects the memory session. Otherwise the body's `user` field is used, then `--default-session`. |
| `X-Memory-Mode: off` header | Pure passthrough; nothing recorded or injected. |
| Response `X-Memory-Tokens`, `X-Memory-Dropped-Messages` | How much memory was injected and how many client messages were trimmed. |

Other `/v1/*` routes (`/v1/models`, `/v1/embeddings`, …) pass straight through.
Admin endpoints:

| Endpoint | Purpose |
| --- | --- |
| `GET /memory/sessions` | List sessions. |
| `GET /memory/sessions/{id}` | Session state, stats, last background compaction. |
| `PATCH /memory/sessions/{id}` | Set `project_name`, `pinned_summary`, `current_task`, `memory_notes`; `add_decisions`, `add_open_questions`, `resolve_open_questions`. |
| `GET /memory/sessions/{id}/search?q=` | Search long-term memory. |
| `GET /memory/sessions/{id}/context?q=` | Preview the memory block for a query. |
| `POST /memory/sessions/{id}/compact[?force=true]` | Run the trigger now, or force-compact everything not pinned. |
| `POST /memory/sessions/{id}/rebuild-index` | Rebuild the cold index from warm sections. |
| `GET /health` | Liveness (unauthenticated). |

Every option is also an environment variable `MEMORY_<OPTION>`, e.g.
`MEMORY_UPSTREAM_URL`, `MEMORY_CONTEXT_TOKENS`, `MEMORY_SUMMARIZER=ollama`.
The proxy binds to `127.0.0.1` by default. If you expose it, set `--api-key`;
clients must then send it as a Bearer token, and it is never forwarded upstream
(use `--upstream-api-key` for the model server's key). Without `--api-key`, a
client's `Authorization` header is passed through to the upstream.

Set `--context-tokens` to what your model actually runs with (for Ollama, the
model's `num_ctx`). Budgets use a rough 4-characters-per-token estimate.

## Semantic retrieval (embeddings)

Lexical search finds exact words; embeddings also find paraphrases ("what did we
choose for the db?" → "Decision: use Postgres"). They're optional:

```python
from memory_manager import OpenAIEmbedder, TieredMemoryManager

manager = TieredMemoryManager(
    "demo",
    embedder=OpenAIEmbedder("http://127.0.0.1:11434/v1", model="nomic-embed-text",
                            query_prefix="search_query: ", document_prefix="search_document: "),
)
```

For the proxy: `--embed-url http://127.0.0.1:11434/v1 --embed-model nomic-embed-text`.
Any OpenAI-compatible `/v1/embeddings` works (Ollama, llama-server started with
`--embeddings` and an embedding model, LM Studio, vLLM).

- Warm sections and cold chunks are embedded when indexed (in the proxy, that
  happens in the background worker); one query embedding is computed per request.
- Semantic similarity can only *raise* a memory's lexical score, so exact matches
  never get worse. The baseline adapts to each model's similarity range.
- If the embedding server is down, retrieval silently falls back to lexical
  search, and `backfill_embeddings()` (run by the background worker) fills the
  gaps later. This also re-embeds everything after you switch embedding models.
- Search is brute force per session, using numpy if it's installed. That's fine up
  to tens of thousands of chunks per session.

## Metrics, verbose mode and `/memory` commands

The proxy logs one row per request and the library one row per compaction (a few
hundred bytes each; request rows are pruned after `request_log_retention_days`,
default 30). Nothing is computed until something asks for it. Ways to look:

| Where | What |
| --- | --- |
| `/memory stats` typed in any chat | Full report for the session, answered by the proxy. The model never sees it. |
| `/memory verbose on` (or `--verbose footer`, or header `X-Memory-Verbose: 1`) | One summary line appended to every reply. |
| `GET /memory/sessions/{id}/metrics` · `/report` | JSON / text report. |
| `GET /memory/metrics` · `memory-manager-report --db …` | Aggregates grouped by **model @ context size**, for comparing models and configurations. |
| `--metrics-log metrics.jsonl --metrics-interval 300` | Periodic snapshots of every active session, for offline analysis. |

Example footer:

```
⟦memory_manager⟧ context 61% (4.9k/8.2k) · history 38.2k→sent as 4.9k (7.8×, 31 msgs displaced) · recalled 3 (semantic) · hot 6 · warm 12 · cold 30 · compaction 9.4:1 · reach 4.7× window · +12ms
```

The footer and `/memory` exchanges are stripped from incoming history, so they
never reach the model or memory. Other commands: `/memory search <q>`,
`/memory goal <text>`, `/memory help`.

What the numbers mean:

- **context fill**: prompt tokens / context window. Uses real counts when the
  upstream reports `usage` or llama-server `timings`, otherwise the estimate.
- **displaced**: share of the client's history that was trimmed and represented
  by memory instead.
- **compression**: client history tokens / (history sent + memory block). Below
  1× means memory currently costs more than it saves (short chats); it rises once
  trimming starts.
- **reach**: everything the session has recorded, measured in context windows.
- **compaction ratio**: raw text in / summary out. The heuristic summarizer
  barely compresses; an LLM summarizer should reach 5–20:1.
- **KV cache reuse**: share of the prompt the upstream served from its prompt
  cache (llama-server reports this). This is what the cache-friendly layout below
  protects.
- **token estimate ×**: real tokens / estimated tokens. The proxy learns this per
  model and corrects its budgets automatically.

## Backend notes: llama.cpp, Ollama, LM Studio

The proxy speaks plain OpenAI chat-completions, so anything that serves
`/v1/chat/completions` works, including **llama-server** (from llama.cpp).
Specifics:

- **llama-cli is not supported.** It's an interactive terminal program with no
  HTTP API. Use `llama-server` from the same build, or call the Python library
  directly from your own code.
- **Context size**: `--context-tokens auto` reads `n_ctx` from llama-server's
  `/props` (or Ollama's `/api/ps`). With `llama-server --parallel N` each slot
  gets `-c / N` tokens; give the proxy the per-slot figure.
- **Prompt (KV) cache**: llama-server and Ollama reuse the cached prefix of the
  previous prompt. Changing early tokens forces the whole prompt to be
  reprocessed, which is slow on CPU. The default `--memory-placement split`
  keeps the system message stable (it changes only when compaction updates the
  summary) and puts per-turn recall in the last user turn. History trimming uses
  hysteresis (`--trim-hysteresis 0.7`) so the cut point moves rarely. Watch
  `KV cache reuse` in the metrics.
- **Reasoning models**: `<think>…</think>` blocks are removed from recorded replies
  and from resent history (`--no-strip-reasoning` keeps them). When llama-server
  runs with `--reasoning-format` (or Ollama returns `thinking`), reasoning arrives
  in separate fields and is ignored anyway.
- **Chat templates**: memory is added to the first system message and the last
  user message only, never as extra mid-conversation system messages, which some
  templates (Gemma, strict Mistral) reject.
- **Ollama's default context is small** and Ollama silently truncates prompts
  that exceed it, which can cut off the memory block. Set `OLLAMA_CONTEXT_LENGTH`
  or `num_ctx` in a Modelfile, then pass the same value to `--context-tokens` (or
  use `auto`).
- **Embeddings** need an embedding model. On llama.cpp that's a separate
  `llama-server --embeddings -m <embedding-model>.gguf` instance; point
  `--embed-url` at it.

## Development

```bash
pip install -e ".[dev]"
python -m pytest
```

Server tests are skipped when FastAPI/httpx aren't installed.

### Upgrading

0.3 upgrades existing databases in place (schema v2 only adds tables).

#### From 0.1

0.2 replaced the JSON-file tiers (`base_paths=`, `/dev/shm` hot files) with the
SQLite database. Constructor arguments after `pinned_summary` are now
keyword-only. `EvictionManager` / `maybe_offload()` were removed: they were
never wired in, and the tag rules above replace them. Old JSON data is not
migrated automatically.
