"""OpenAI-compatible memory proxy.

Point any OpenAI-compatible chat client at this server instead of your model
server (Ollama, LM Studio, llama.cpp, vLLM, ...). For ``/v1/chat/completions`` it:

1. records new user/assistant messages from the request into the session's memory;
2. keeps as much recent client history as fits the budget, drops the rest, and
   injects a memory block (goal, rolling summary, relevant long-term memories,
   and any live turns that were dropped) into the system message;
3. forwards the request upstream, streaming or not;
4. records the reply and schedules compaction in the background.

Other ``/v1/*`` routes (``/v1/models``, ``/v1/embeddings``, ...) pass through.

Session selection: ``X-Memory-Session`` header, else the request's ``user``
field, else the configured default. ``X-Memory-Mode: off`` bypasses memory.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

try:
    import httpx
    from fastapi import Depends, FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse, Response, StreamingResponse
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover - exercised only without extras
    raise ImportError(
        "the memory server needs optional dependencies: pip install 'memory-manager[server]'"
    ) from exc

from .config import ServerConfig
from .service import CompactionWorker, MemoryService, PreparedChat

log = logging.getLogger(__name__)

# Hop-by-hop / recomputed headers that must not be copied between connections.
_SKIP_RESPONSE_HEADERS = {"content-length", "transfer-encoding", "connection", "content-encoding", "keep-alive"}


class SessionUpdate(BaseModel):
    project_name: str | None = None
    pinned_summary: str | None = None
    current_task: str | None = None
    memory_notes: str | None = None
    add_decisions: list[str] | None = None
    add_open_questions: list[str] | None = None
    resolve_open_questions: list[str] | None = None


def create_app(config: ServerConfig | None = None) -> FastAPI:
    config = config or ServerConfig.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        service = MemoryService(config)
        worker = CompactionWorker(service)
        client = httpx.AsyncClient(
            base_url=config.upstream_url,
            timeout=httpx.Timeout(config.upstream_timeout, connect=10.0),
            transport=config.upstream_transport,
        )
        app.state.service, app.state.worker, app.state.client = service, worker, client
        worker.start()
        try:
            yield
        finally:
            await worker.stop()
            await client.aclose()
            service.close()

    app = FastAPI(title="memory-manager proxy", version="0.2.0", lifespan=lifespan)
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

    # -- schedule compaction after a reply -------------------------------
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
        prepared = await asyncio.to_thread(service.prepare, session_id, messages)
        outgoing = {**body, "messages": prepared.messages}
        memory_headers = {
            "X-Memory-Session": prepared.session_id,
            "X-Memory-Tokens": str(prepared.memory_tokens),
            "X-Memory-Dropped-Messages": str(prepared.dropped),
        }

        if body.get("stream"):
            return await _stream_chat(client, outgoing, upstream_headers(request), memory_headers, prepared, service, worker)

        try:
            upstream = await client.post("/chat/completions", json=outgoing, headers=upstream_headers(request))
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"upstream unavailable: {exc}") from exc
        response = _relay(upstream, extra_headers=memory_headers)
        if upstream.is_success:
            try:
                reply = upstream.json()["choices"][0]["message"].get("content") or ""
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                reply = ""
            await after_reply(service, worker, prepared, reply)
        return response

    async def _stream_chat(
        client: httpx.AsyncClient,
        outgoing: dict[str, Any],
        headers: dict[str, str],
        memory_headers: dict[str, str],
        prepared: PreparedChat,
        service: MemoryService,
        worker: CompactionWorker,
    ) -> Response:
        try:
            upstream = await client.send(
                client.build_request("POST", "/chat/completions", json=outgoing, headers=headers), stream=True
            )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"upstream unavailable: {exc}") from exc
        if not upstream.is_success:
            content = await upstream.aread()
            await upstream.aclose()
            return Response(content, status_code=upstream.status_code,
                            media_type=upstream.headers.get("content-type"), headers=memory_headers)

        async def relay() -> AsyncIterator[bytes]:
            pieces: list[str] = []
            finished = False
            buffer = b""
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
                    buffer += chunk
                    *lines, buffer = buffer.split(b"\n")
                    for line in lines:
                        done, text = _parse_sse_line(line)
                        finished = finished or done
                        if text:
                            pieces.append(text)
                if buffer:
                    done, text = _parse_sse_line(buffer)
                    finished = finished or done
                    if text:
                        pieces.append(text)
            finally:
                await upstream.aclose()
            # Only remember replies that completed (not ones cut off by a disconnect).
            if finished:
                await after_reply(service, worker, prepared, "".join(pieces))

        return StreamingResponse(
            relay(),
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "text/event-stream"),
            headers={**memory_headers, "Cache-Control": "no-cache"},
        )

    # -- admin -----------------------------------------------------------
    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "upstream": config.upstream_url}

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
        text = await asyncio.to_thread(manager.build_context_for_llm, q, budget)
        return {"context": text}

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


def _parse_sse_line(line: bytes) -> tuple[bool, str]:
    """Return (stream finished?, content delta) for one SSE line."""
    line = line.strip()
    if not line.startswith(b"data:"):
        return False, ""
    data = line[5:].strip()
    if data == b"[DONE]":
        return True, ""
    try:
        event = json.loads(data)
        choice = event["choices"][0]
    except (ValueError, KeyError, IndexError, TypeError):
        return False, ""
    delta = choice.get("delta") or {}
    content = delta.get("content") if isinstance(delta, dict) else None
    return bool(choice.get("finish_reason")), content if isinstance(content, str) else ""
