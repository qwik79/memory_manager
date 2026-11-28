"""End-to-end tests of the proxy against a fake OpenAI-compatible upstream."""

import json

import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from memory_manager import TieredMemoryManager  # noqa: E402
from memory_manager.server import ServerConfig, create_app  # noqa: E402


class FakeUpstream:
    """Records what the proxy sends and answers like an OpenAI-compatible server."""

    def __init__(self, reply="The API listens on port 8443."):
        self.reply = reply
        self.requests: list[dict] = []
        self.headers: list[dict] = []
        self.status = 200
        self.usage = None  # e.g. {"prompt_tokens": 120, "completion_tokens": 9}
        self.timings = None  # llama-server style {"prompt_n": .., "cache_n": ..}
        self.props = None

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.headers.append(dict(request.headers))
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"object": "list", "data": [{"id": "fake-model"}]})
        if request.url.path.endswith("/props"):
            return httpx.Response(200, json=self.props) if self.props else httpx.Response(404)
        if request.url.path.endswith("/api/ps"):
            return httpx.Response(404)
        body = json.loads(request.content)
        self.requests.append(body)
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "boom"}})
        if body.get("stream"):
            words = self.reply.split(" ")
            events = []
            for i, word in enumerate(words):
                piece = word if i == 0 else " " + word
                events.append({"choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]})
            final = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            if self.timings:
                final["timings"] = self.timings
            events.append(final)
            sse = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
            return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})
        payload = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": self.reply}, "finish_reason": "stop"}],
        }
        if self.usage:
            payload["usage"] = self.usage
        if self.timings:
            payload["timings"] = self.timings
        return httpx.Response(200, json=payload)

    @property
    def last_user(self) -> str:
        return self.requests[-1]["messages"][-1]["content"]

    @property
    def last_system(self) -> str:
        messages = self.requests[-1]["messages"]
        return messages[0]["content"] if messages[0]["role"] == "system" else ""


@pytest.fixture
def upstream():
    return FakeUpstream()


@pytest.fixture
def make_client(tmp_path, upstream):
    clients = []

    def factory(**overrides):
        overrides.setdefault("background_compaction", False)
        config = ServerConfig(
            upstream_url="http://upstream.test/v1",
            db_path=tmp_path / "server.sqlite3",
            upstream_transport=httpx.MockTransport(upstream.handler),
            **overrides,
        )
        client = TestClient(create_app(config))
        client.__enter__()
        clients.append(client)
        return client

    yield factory
    for client in clients:
        client.__exit__(None, None, None)


def chat(client, messages, session="proj", **extra):
    return client.post(
        "/v1/chat/completions",
        json={"model": "fake-model", "messages": messages, **extra},
        headers={"X-Memory-Session": session},
    )


def test_non_streaming_records_and_injects_memory(make_client, upstream):
    client = make_client()
    messages = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Which port?"}]
    response = chat(client, messages)
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == upstream.reply
    assert response.headers["x-memory-session"] == "proj"
    assert upstream.last_system.startswith("You are helpful.")
    assert "Current user instructions override" in upstream.last_system

    state = client.get("/memory/sessions/proj").json()
    assert state["stats"]["live_entries"] == 2  # user message + recorded reply


def test_resent_history_is_not_recorded_twice(make_client, upstream):
    client = make_client()
    history = [{"role": "user", "content": "Which port?"}]
    chat(client, history)
    history += [{"role": "assistant", "content": upstream.reply}, {"role": "user", "content": "And the host?"}]
    upstream.reply = "localhost"
    chat(client, history)
    entries = client.get("/memory/sessions/proj").json()["stats"]["live_entries"]
    assert entries == 4


def test_streaming_relays_chunks_and_records_reply(make_client, upstream):
    client = make_client()
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "Which port?"}]},
        headers={"X-Memory-Session": "s"},
    ) as response:
        assert response.status_code == 200
        body = b"".join(response.iter_bytes()).decode()
    assert "data: [DONE]" in body
    assert '" 8443."' in body
    session = TieredMemoryManager("s", db_path=client.app.state.config.db_path)
    contents = [e["content"] for e in session.hot_buffer.get_entries()]
    assert contents == ["Which port?", "The API listens on port 8443."]


def test_memory_survives_beyond_client_history(make_client, upstream):
    client = make_client(context_tokens=1200, reply_reserve_tokens=200, keep_recent=2)
    history = [{"role": "user", "content": "Remember: the deployment region is eu-west-1."}]
    upstream.reply = "Noted, eu-west-1."
    chat(client, history)
    history.append({"role": "assistant", "content": upstream.reply})
    for i in range(12):
        upstream.reply = f"reply {i} " + "filler " * 60
        history.append({"role": "user", "content": f"question {i} " + "padding " * 60})
        chat(client, history)
        history.append({"role": "assistant", "content": upstream.reply})

    history.append({"role": "user", "content": "What is the deployment region?"})
    response = chat(client, history)
    assert int(response.headers["x-memory-dropped-messages"]) > 0
    sent = upstream.requests[-1]["messages"]
    sent_text = json.dumps(sent)
    # The first message was dropped from the forwarded history, yet memory still carries it.
    assert all("Remember: the deployment region" not in str(m.get("content")) for m in sent[1:])
    assert "eu-west-1" in sent_text
    assert sent[-1]["content"] == "What is the deployment region?"
    state = client.get("/memory/sessions/proj").json()
    assert state["stats"]["warm_sections"] >= 1


def test_background_worker_compacts(make_client, upstream):
    client = make_client(background_compaction=True, context_tokens=600, reply_reserve_tokens=100, keep_recent=0)
    upstream.reply = "ok " * 300
    chat(client, [{"role": "user", "content": "x " * 1000}])
    client.portal.call(client.app.state.worker.join)
    state = client.get("/memory/sessions/proj").json()
    assert state["stats"]["warm_sections"] >= 1
    assert state["last_compaction"]["should_offload"] is True


def test_upstream_error_is_relayed_and_not_recorded(make_client, upstream):
    client = make_client()
    upstream.status = 500
    response = chat(client, [{"role": "user", "content": "hi"}])
    assert response.status_code == 500
    assert client.get("/memory/sessions/proj").json()["stats"]["live_entries"] == 1  # only the user msg


def test_upstream_unreachable_returns_502(tmp_path):
    def down(request):
        raise httpx.ConnectError("refused")

    config = ServerConfig(db_path=tmp_path / "db.sqlite3", upstream_transport=httpx.MockTransport(down))
    with TestClient(create_app(config)) as client:
        assert chat(client, [{"role": "user", "content": "hi"}]).status_code == 502


def test_memory_mode_off_is_pure_passthrough(make_client, upstream):
    client = make_client()
    messages = [{"role": "user", "content": "hi"}]
    client.post("/v1/chat/completions", json={"model": "m", "messages": messages}, headers={"X-Memory-Mode": "off"})
    assert upstream.requests[-1]["messages"] == messages
    assert client.get("/memory/sessions").json() == []


def test_session_from_user_field_and_isolation(make_client, upstream):
    client = make_client()
    client.post("/v1/chat/completions", json={"model": "m", "user": "alice", "messages": [{"role": "user", "content": "a"}]})
    client.post("/v1/chat/completions", json={"model": "m", "user": "bob", "messages": [{"role": "user", "content": "b"}]})
    ids = {s["session_id"] for s in client.get("/memory/sessions").json()}
    assert ids == {"alice", "bob"}


def test_admin_patch_sets_goal_used_in_prompt(make_client, upstream):
    client = make_client()
    patched = client.patch(
        "/memory/sessions/proj",
        json={"pinned_summary": "Ship the billing service", "add_decisions": ["Use Postgres"]},
    ).json()
    assert patched["session"]["pinned_summary"] == "Ship the billing service"
    chat(client, [{"role": "user", "content": "status?"}])
    assert "Ship the billing service" in upstream.last_system
    assert "Use Postgres" in upstream.last_system


def test_search_and_rebuild_endpoints(make_client, upstream):
    client = make_client()
    chat(client, [{"role": "user", "content": "the cache uses redis"}])
    client.post("/memory/sessions/proj/compact", params={"force": True})
    client.post("/memory/sessions/proj/compact", params={"force": True})
    hits = client.get("/memory/sessions/proj/search", params={"q": "redis cache"}).json()
    assert hits and "redis" in hits[0]["content"]
    assert client.post("/memory/sessions/proj/rebuild-index").json()["cold_chunks"] >= 1


def test_passthrough_models(make_client):
    client = make_client()
    assert client.get("/v1/models").json()["data"][0]["id"] == "fake-model"


def test_api_key_required_when_configured(make_client, upstream):
    client = make_client(api_key="s3cret", upstream_api_key="up-key")
    assert chat(client, [{"role": "user", "content": "hi"}]).status_code == 401
    ok = client.post(
        "/v1/chat/completions",
        json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": "Bearer s3cret"},
    )
    assert ok.status_code == 200
    assert upstream.headers[-1]["authorization"] == "Bearer up-key"  # client key not leaked upstream
    assert client.get("/health").status_code == 200  # health stays open


def test_bad_request_body(make_client):
    client = make_client()
    assert client.post("/v1/chat/completions", content=b"nope").status_code == 400
    assert client.post("/v1/chat/completions", json={"messages": "x"}).status_code == 400
