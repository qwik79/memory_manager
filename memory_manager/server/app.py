"""OpenAI-compatible memory proxy.

Point any OpenAI-compatible chat client at this server instead of your model
server (Ollama, llama-server, LM Studio, vLLM, ...). For ``/v1/chat/completions``:

1. new user/assistant messages are recorded into the session's memory;
2. as much recent client history as fits the budget is kept and the rest is
   dropped; memory (goal, rolling summary, relevant long-term memories, and any
   live turns that were dropped) is injected;
3. the request is forwarded upstream, streaming or not;
4. the reply is recorded, a metrics row is logged, and compaction is scheduled.

``/memory ...`` chat messages are answered by the proxy itself. Other ``/v1/*``
routes pass through.

Session selection: ``X-Memory-Session`` header, else the request's ``user``
field, else the configured default. ``X-Memory-Mode: off`` bypasses memory.
``X-Memory-Verbose: 1|0`` overrides the verbose footer for one request.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

try:
    import httpx
    from fastapi import Depends, FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover - exercised only without extras
    raise ImportError(
        "the memory server needs optional dependencies: pip install 'memory-manager[server]'"
    ) from exc

from .. import metrics as metrics_mod
from .config import ServerConfig
from .history import is_command, message_text
from .service import CompactionWorker, MemoryService, MetricsReporter, PreparedChat

log = logging.getLogger(__name__)

# Hop-by-hop / recomputed headers that must not be copied between connections.
_SKIP_RESPONSE_HEADERS = {"content-length", "transfer-encoding", "connection", "content-encoding", "keep-alive"}
DEFAULT_CONTEXT_TOKENS = 8192


class SessionUpdate(BaseModel):
    project_name: str | None = None
    pinned_summary: str | None = None
    current_task: str | None = None
    memory_notes: str | None = None
    add_decisions: list[str] | None = None
    add_open_questions: list[str] | None = None
    resolve_open_questions: list[str] | None = None


async def detect_context_tokens(client: "httpx.AsyncClient", upstream_url: str) -> int | None:
    """Ask the upstream for its context window (llama-server /props, Ollama /api/ps)."""
    root = upstream_url[:-3] if upstream_url.endswith("/v1") else upstream_url
    try:
        response = await client.get(f"{root}/props", timeout=5.0)
        if response.is_success:
            props = response.json()
            settings = props.get("default_generation_settings") or {}
            n_ctx = settings.get("n_ctx") or props.get("n_ctx")
            if isinstance(n_ctx, int) and n_ctx > 0:
                return n_ctx
    except (httpx.HTTPError, ValueError, AttributeError):
        pass
    try:
        response = await client.get(f"{root}/api/ps", timeout=5.0)
        if response.is_success:
            for model in response.json().get("models") or []:
                n_ctx = model.get("context_length")
                if isinstance(n_ctx, int) and n_ctx > 0:
                    return n_ctx
    except (httpx.HTTPError, ValueError, AttributeError):
        pass
    return None


def create_app(config: ServerConfig | None = None) -> FastAPI:
    config = config or ServerConfig.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        client = httpx.AsyncClient(
            base_url=config.upstream_url,
            timeout=httpx.Timeout(config.upstream_timeout, connect=10.0),
            transport=config.upstream_transport,
        )
        if not config.context_tokens:
            detected = await detect_context_tokens(client, config.upstream_url)
            config.context_tokens = detected or DEFAULT_CONTEXT_TOKENS
            log.info("context window: %s tokens (%s)", config.context_tokens,
                     "detected from upstream" if detected else "default; detection failed")
            if config.context_tokens <= config.reply_reserve_tokens:
                config.reply_reserve_tokens = config.context_tokens // 4
        service = MemoryService(config)
        worker = CompactionWorker(service)
        reporter = MetricsReporter(service, config.metrics_log, config.metrics_interval)
        app.state.service, app.state.worker, app.state.client = service, worker, client
        app.state.reporter = reporter
        worker.start()
        reporter.start()
        try:
            yield
        finally:
            await worker.stop()
            await reporter.stop()
            await client.aclose()
            service.close()

    app = FastAPI(title="memory-manager proxy", version="0.3.0", lifespan=lifespan)
    app.state.config = config

    # -- auth ------------------------------------------------------------
    def require_api_key(request: Request) -> None:
        if not config.api_key:
            return
        supplied = request.headers.get("x-api-key") or ""
        auth = request.headers.get("authorization") or ""
        if auth.lower().startswith("bearer "):
            supplied = supplied or auth[7:].strip()
        if not secrets.compare_digest(supplied.encode(), config.api_key.encode()):
            raise HTTPException(status_code=401, detail="invalid or missing API key")

    def upstream_headers(request: Request) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if config.upstream_api_key:
            headers["Authorization"] = f"Bearer {config.upstream_api_key}"
        elif not config.api_key and request.headers.get("authorization"):
            # No proxy auth configured: the client's key is meant for the upstream.
            headers["Authorization"] = request.headers["authorization"]
        return headers

    def services(request: Request) -> tuple[MemoryService, CompactionWorker, httpx.AsyncClient]:
        state = request.app.state
        return state.service, state.worker, state.client

    async def after_reply(service: MemoryService, worker: CompactionWorker, prepared: PreparedChat, text: str) -> None:
        entry_id = await asyncio.to_thread(service.record_reply, prepared, text)
        if entry_id is None:
            return
        if config.background_compaction:
            worker.schedule(prepared.session_id)
        else:
            await asyncio.to_thread(service.compact, prepared.session_id)

    # -- chat completions ------------------------------------------------
    @app.post("/v1/chat/completions", dependencies=[Depends(require_api_key)])
    async def chat_completions(request: Request) -> Response:
        service, worker, client = services(request)
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise HTTPException(status_code=400, detail="request body must be JSON")
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
            raise HTTPException(status_code=400, detail="'messages' must be a list")
        messages = [m for m in body["messages"] if isinstance(m, dict)]

        if request.headers.get("x-memory-mode", "").lower() == "off":
            return await _forward_json(client, "POST", "/chat/completions", body, upstream_headers(request))

        session_id = service.resolve_session(request.headers.get("x-memory-session") or body.get("user"))
        if config.commands and messages and is_command(messages[-1]):
            text = await asyncio.to_thread(service.handle_command, session_id, message_text(messages[-1]))
            return _synthesized_reply(body, text, {"X-Memory-Session": session_id, "X-Memory-Command": "1"})

        prepared = await asyncio.to_thread(
            service.prepare, session_id, messages, body.get("model"), request.headers.get("x-memory-verbose")
        )
        outgoing = {**body, "messages": prepared.messages}
        memory_headers = {
            "X-Memory-Session": prepared.session_id,
            "X-Memory-Tokens": str(prepared.memory_tokens),
            "X-Memory-Dropped-Messages": str(prepared.dropped),
            "X-Memory-Retrieved": str(prepared.row.get("retrieved", 0)),
        }

        if body.get("stream"):
            return await _stream_chat(client, outgoing, upstream_headers(request), memory_headers, prepared,
                                      service, worker)

        started = time.perf_counter()
        try:
            upstream = await client.post("/chat/completions", json=outgoing, headers=upstream_headers(request))
        except httpx.HTTPError as exc:
            await asyncio.to_thread(service.log_request, prepared, 502, None, False)
            raise HTTPException(status_code=502, detail=f"upstream unavailable: {exc}") from exc
        upstream_ms = (time.perf_counter() - started) * 1000
        payload: Any = None
        if upstream.is_success:
            try:
                payload = upstream.json()
            except ValueError:
                payload = None
        usage = payload.get("usage") if isinstance(payload, dict) else None
        timings = payload.get("timings") if isinstance(payload, dict) else None
        await asyncio.to_thread(service.log_request, prepared, upstream.status_code, upstream_ms, False, usage, timings)
        if not isinstance(payload, dict):
            return _relay(upstream, extra_headers=memory_headers)

        try:
            message = payload["choices"][0]["message"]
            reply = message.get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError):
            message, reply = None, ""
        await after_reply(service, worker, prepared, reply if isinstance(reply, str) else "")
        if prepared.footer and isinstance(message, dict) and isinstance(reply, str) and not message.get("tool_calls"):
            message["content"] = reply + prepared.footer
            headers = {k: v for k, v in upstream.headers.items() if k.lower() not in _SKIP_RESPONSE_HEADERS}
            return JSONResponse(payload, status_code=upstream.status_code, headers={**headers, **memory_headers})
        return _relay(upstream, extra_headers=memory_headers)

    async def _stream_chat(
        client: httpx.AsyncClient,
        outgoing: dict[str, Any],
        headers: dict[str, str],
        memory_headers: dict[str, str],
        prepared: PreparedChat,
        service: MemoryService,
        worker: CompactionWorker,
    ) -> Response:
        started = time.perf_counter()
        try:
            upstream = await client.send(
                client.build_request("POST", "/chat/completions", json=outgoing, headers=headers), stream=True
            )
        except httpx.HTTPError as exc:
            await asyncio.to_thread(service.log_request, prepared, 502, None, True)
            raise HTTPException(status_code=502, detail=f"upstream unavailable: {exc}") from exc
        if not upstream.is_success:
            content = await upstream.aread()
            await upstream.aclose()
            await asyncio.to_thread(service.log_request, prepared, upstream.status_code,
                                    (time.perf_counter() - started) * 1000, True)
            return Response(content, status_code=upstream.status_code,
                            media_type=upstream.headers.get("content-type"), headers=memory_headers)

        async def relay() -> AsyncIterator[bytes]:
            state: dict[str, Any] = {"pieces": [], "finished": False, "usage": None, "timings": None,
                                     "footer_sent": not prepared.footer, "has_tool_calls": False}
            buffer = b""

            def process(line: bytes) -> list[bytes]:
                event, done = _parse_sse_event(line)
                finish = False
                if event is not None:
                    state["usage"] = event.get("usage") or state["usage"]
                    state["timings"] = event.get("timings") or state["timings"]
                    choices = event.get("choices") or []
                    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
                    delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                    if isinstance(delta.get("content"), str):
                        state["pieces"].append(delta["content"])
                    if delta.get("tool_calls"):
                        state["has_tool_calls"] = True
                    finish = bool(choice.get("finish_reason"))
                state["finished"] = state["finished"] or done or finish
                out = []
                if (finish or done) and not state["footer_sent"]:
                    state["footer_sent"] = True
                    if not state["has_tool_calls"]:
                        out.append(_footer_event(event, prepared.footer))
                out.append(line + b"\n")
                return out

            try:
                async for chunk in upstream.aiter_bytes():
                    buffer += chunk
                    *lines, buffer = buffer.split(b"\n")
                    out: list[bytes] = []
                    for line in lines:
                        out.extend(process(line))
                    if out:
                        yield b"".join(out)
                if buffer:
                    yield b"".join(process(buffer))
            finally:
                await upstream.aclose()
                # Synchronous on purpose: this may run while the task is being cancelled.
                service.log_request(prepared, upstream.status_code, (time.perf_counter() - started) * 1000,
                                    True, state["usage"], state["timings"])
            # Only remember replies that completed (not ones cut off by a disconnect).
            if state["finished"]:
                await after_reply(service, worker, prepared, "".join(state["pieces"]))

        return StreamingResponse(
            relay(),
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "text/event-stream"),
            headers={**memory_headers, "Cache-Control": "no-cache"},
        )

    # -- admin & metrics -------------------------------------------------
    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "upstream": config.upstream_url, "context_tokens": config.context_tokens}

    @app.get("/memory/sessions", dependencies=[Depends(require_api_key)])
    async def list_sessions(request: Request) -> list[dict[str, Any]]:
        service, _, _ = services(request)
        return await asyncio.to_thread(service.sessions.list_sessions)

    @app.get("/memory/sessions/{session_id}", dependencies=[Depends(require_api_key)])
    async def get_session(session_id: str, request: Request) -> dict[str, Any]:
        service, worker, _ = services(request)
        sid = service.resolve_session(session_id)
        described = await asyncio.to_thread(service.describe, sid)
        described["last_compaction"] = worker.last_results.get(sid)
        return described

    @app.patch("/memory/sessions/{session_id}", dependencies=[Depends(require_api_key)])
    async def patch_session(session_id: str, update: SessionUpdate, request: Request) -> dict[str, Any]:
        service, _, _ = services(request)
        sid = service.resolve_session(session_id)
        return await asyncio.to_thread(lambda: service.update_session(sid, **update.model_dump()))

    @app.get("/memory/sessions/{session_id}/metrics", dependencies=[Depends(require_api_key)])
    async def session_metrics(session_id: str, request: Request) -> dict[str, Any]:
        service, _, _ = services(request)
        return await asyncio.to_thread(service.metrics, service.resolve_session(session_id))

    @app.get("/memory/sessions/{session_id}/report", dependencies=[Depends(require_api_key)])
    async def session_report(session_id: str, request: Request) -> PlainTextResponse:
        service, _, _ = services(request)
        data = await asyncio.to_thread(service.metrics, service.resolve_session(session_id))
        return PlainTextResponse(metrics_mod.report(data))

    @app.get("/memory/metrics", dependencies=[Depends(require_api_key)])
    async def global_metrics(request: Request, days: float | None = None) -> dict[str, Any]:
        service, _, _ = services(request)
        since = time.time() - days * 86_400 if days else None

        def collect() -> dict[str, Any]:
            return {
                "models": metrics_mod.model_metrics(service.db, since),
                "compaction": metrics_mod.compaction_metrics(service.db),
                "token_calibration": dict(service._calibration),
            }

        return await asyncio.to_thread(collect)

    @app.get("/memory/sessions/{session_id}/search", dependencies=[Depends(require_api_key)])
    async def search(session_id: str, q: str, request: Request, k: int = 8) -> list[dict[str, Any]]:
        service, _, _ = services(request)
        manager = service.manager(service.resolve_session(session_id))
        results = await asyncio.to_thread(manager.refresh_context, q, max(1, min(k, 50)))
        return [{"source": r.source, "id": r.identifier, "relevance": round(r.relevance, 4),
                 "content": r.content, "metadata": r.metadata} for r in results]

    @app.get("/memory/sessions/{session_id}/context", dependencies=[Depends(require_api_key)])
    async def preview_context(session_id: str, request: Request, q: str = "") -> dict[str, Any]:
        service, _, _ = services(request)
        manager = service.manager(service.resolve_session(session_id))
        budget = int(config.prompt_budget * config.memory_share)
        stable, volatile, info = await asyncio.to_thread(manager.build_context_parts, q, budget)
        return {"stable": stable, "volatile": volatile, "info": info}

    @app.post("/memory/sessions/{session_id}/compact", dependencies=[Depends(require_api_key)])
    async def compact(session_id: str, request: Request, force: bool = False) -> dict[str, Any]:
        service, _, _ = services(request)
        sid = service.resolve_session(session_id)
        if force:
            compactor = service._compactor(sid)
            section_id = await asyncio.to_thread(lambda: compactor.compact_hot_to_warm(keep_recent=0))
            return {"forced": True, "warm_section_id": section_id}
        return await asyncio.to_thread(service.compact, sid)

    @app.post("/memory/sessions/{session_id}/rebuild-index", dependencies=[Depends(require_api_key)])
    async def rebuild(session_id: str, request: Request) -> dict[str, Any]:
        service, _, _ = services(request)
        manager = service.manager(service.resolve_session(session_id))
        chunks = await asyncio.to_thread(manager.rebuild_cold_index)
        return {"cold_chunks": len(chunks)}

    # -- passthrough -----------------------------------------------------
    @app.api_route("/v1/{path:path}", methods=["GET", "POST"], dependencies=[Depends(require_api_key)])
    async def passthrough(path: str, request: Request) -> Response:
        _, _, client = services(request)
        body = await request.body()
        headers = upstream_headers(request)
        if request.headers.get("content-type"):
            headers["Content-Type"] = request.headers["content-type"]
        try:
            upstream = await client.request(
                request.method, f"/{path}", content=body or None, headers=headers, params=request.query_params
            )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"upstream unavailable: {exc}") from exc
        return _relay(upstream)

    return app


def _synthesized_reply(body: dict[str, Any], text: str, headers: dict[str, str]) -> Response:
    """An OpenAI-shaped completion produced by the proxy itself (for /memory commands)."""
    completion_id = f"chatcmpl-memory-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    model = body.get("model") or "memory-manager"
    if not body.get("stream"):
        return JSONResponse(
            {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            },
            headers=headers,
        )

    def event(delta: dict[str, Any], finish: str | None) -> bytes:
        chunk = {"id": completion_id, "object": "chat.completion.chunk", "created": created, "model": model,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        return f"data: {json.dumps(chunk)}\n\n".encode()

    async def stream() -> AsyncIterator[bytes]:
        yield event({"role": "assistant", "content": text}, None)
        yield event({}, "stop")
        yield b"data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream", headers=headers)


async def _forward_json(
    client: "httpx.AsyncClient", method: str, path: str, body: dict[str, Any], headers: dict[str, str]
) -> Response:
    try:
        if body.get("stream"):
            upstream = await client.send(client.build_request(method, path, json=body, headers=headers), stream=True)

            async def relay() -> AsyncIterator[bytes]:
                try:
                    async for chunk in upstream.aiter_bytes():
                        yield chunk
                finally:
                    await upstream.aclose()

            return StreamingResponse(relay(), status_code=upstream.status_code,
                                     media_type=upstream.headers.get("content-type", "text/event-stream"))
        upstream = await client.request(method, path, json=body, headers=headers)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"upstream unavailable: {exc}") from exc
    return _relay(upstream)


def _relay(upstream: "httpx.Response", extra_headers: dict[str, str] | None = None) -> Response:
    headers = {k: v for k, v in upstream.headers.items() if k.lower() not in _SKIP_RESPONSE_HEADERS}
    headers.update(extra_headers or {})
    return Response(upstream.content, status_code=upstream.status_code, headers=headers)


def _parse_sse_event(line: bytes) -> tuple[dict[str, Any] | None, bool]:
    """Return (parsed JSON event or None, stream finished?) for one SSE line."""
    line = line.strip()
    if not line.startswith(b"data:"):
        return None, False
    data = line[5:].strip()
    if data == b"[DONE]":
        return None, True
    try:
        event = json.loads(data)
    except ValueError:
        return None, False
    return (event, False) if isinstance(event, dict) else (None, False)


def _footer_event(template: dict[str, Any] | None, footer: str) -> bytes:
    """An SSE content chunk carrying the verbose footer, shaped like the upstream's chunks."""
    template = template or {}
    chunk = {
        "id": template.get("id", "chatcmpl-memory"),
        "object": "chat.completion.chunk",
        "created": template.get("created", int(time.time())),
        "model": template.get("model", ""),
        "choices": [{"index": 0, "delta": {"content": footer}, "finish_reason": None}],
    }
    return f"data: {json.dumps(chunk)}\n\n".encode()
