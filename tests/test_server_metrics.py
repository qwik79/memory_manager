"""Verbose footer, /memory commands, request metrics, and llama.cpp-oriented behaviour."""

import json

import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from memory_manager import metrics as metrics_mod  # noqa: E402
from memory_manager.metrics import FOOTER_MARKER  # noqa: E402
from memory_manager.server import ServerConfig, create_app  # noqa: E402
from test_server import FakeUpstream, chat  # noqa: E402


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


def live_entries(client, session="proj"):
    return client.get(f"/memory/sessions/{session}").json()["stats"]["live_entries"]


# -- verbose footer ----------------------------------------------------
def test_footer_is_appended_but_never_stored_or_resent(make_client, upstream):
    client = make_client()
    history = [{"role": "user", "content": "Which port?"}]
    response = client.post("/v1/chat/completions", json={"model": "m", "messages": history},
                           headers={"X-Memory-Session": "proj", "X-Memory-Verbose": "1"})
    content = response.json()["choices"][0]["message"]["content"]
    assert content.startswith(upstream.reply)
    assert FOOTER_MARKER in content and "context" in content

    # The client stores the reply *with* the footer and resends it.
    history += [{"role": "assistant", "content": content}, {"role": "user", "content": "And the host?"}]
    chat(client, history)
    sent = upstream.requests[-1]["messages"]
    assert all(FOOTER_MARKER not in str(m["content"]) for m in sent)
    assert live_entries(client) == 4  # footer did not create a duplicate entry


def test_footer_in_stream_before_finish(make_client, upstream):
    client = make_client(verbose="footer")
    with client.stream("POST", "/v1/chat/completions",
                       json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "port?"}]},
                       headers={"X-Memory-Session": "s"}) as response:
        body = b"".join(response.iter_bytes()).decode()
    events = [line[6:] for line in body.splitlines() if line.startswith("data: ")]
    finish_index = next(i for i, e in enumerate(events) if '"finish_reason": "stop"' in e)
    footer_event = json.loads(events[finish_index - 1])
    assert FOOTER_MARKER in footer_event["choices"][0]["delta"]["content"]
    assert events[-1] == "[DONE]"
    replies = [e for e in client.app.state.service.manager("s").hot_buffer.get_entries() if e["entry_type"] == "assistant"]
    assert replies[0]["content"] == upstream.reply  # footer not recorded


def test_verbose_header_can_disable_server_default(make_client, upstream):
    client = make_client(verbose="footer")
    response = client.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "x"}]},
                           headers={"X-Memory-Verbose": "0"})
    assert FOOTER_MARKER not in response.json()["choices"][0]["message"]["content"]


# -- /memory commands --------------------------------------------------
def test_memory_commands_are_answered_locally(make_client, upstream):
    client = make_client()
    chat(client, [{"role": "user", "content": "the cache uses redis"}])
    calls = len(upstream.requests)

    stats = chat(client, [{"role": "user", "content": "/memory stats"}]).json()
    text = stats["choices"][0]["message"]["content"]
    assert text.startswith(FOOTER_MARKER) and "Storage" in text
    assert len(upstream.requests) == calls  # never reached the model

    reply = chat(client, [{"role": "user", "content": "/memory verbose on"}]).json()
    assert "verbose on" in reply["choices"][0]["message"]["content"]
    assert client.get("/memory/sessions/proj").json()["settings"]["verbose"] == "on"

    history = [
        {"role": "user", "content": "the cache uses redis"},
        {"role": "assistant", "content": upstream.reply},
        {"role": "user", "content": "/memory verbose on"},
        {"role": "assistant", "content": reply["choices"][0]["message"]["content"]},
        {"role": "user", "content": "what next?"},
    ]
    response = chat(client, history)
    sent = json.dumps(upstream.requests[-1]["messages"])
    assert "/memory verbose" not in sent and "verbose on for session" not in sent
    assert FOOTER_MARKER in response.json()["choices"][0]["message"]["content"]  # session setting applied
    assert live_entries(client) == 4  # commands never recorded


def test_memory_command_streaming_and_search(make_client, upstream):
    client = make_client()
    chat(client, [{"role": "user", "content": "the cache uses redis"}])
    client.post("/memory/sessions/proj/compact", params={"force": True})
    with client.stream("POST", "/v1/chat/completions",
                       json={"model": "m", "stream": True,
                             "messages": [{"role": "user", "content": "/memory search redis"}]},
                       headers={"X-Memory-Session": "proj"}) as response:
        body = b"".join(response.iter_bytes()).decode()
    assert "redis" in body and "data: [DONE]" in body
    help_text = chat(client, [{"role": "user", "content": "/memory nonsense"}]).json()
    assert "/memory verbose" in help_text["choices"][0]["message"]["content"]
    goal = chat(client, [{"role": "user", "content": "/memory goal ship v2"}]).json()
    assert "ship v2" in goal["choices"][0]["message"]["content"]
    assert client.get("/memory/sessions/proj").json()["session"]["pinned_summary"] == "ship v2"


# -- request metrics ---------------------------------------------------
def test_request_log_and_metrics_endpoints(make_client, upstream):
    client = make_client(context_tokens=4096, reply_reserve_tokens=512)
    upstream.usage = {"prompt_tokens": 300, "completion_tokens": 12}
    upstream.timings = {"prompt_n": 40, "cache_n": 260}
    chat(client, [{"role": "user", "content": "hello there"}], model="llama-3-8b")
    data = client.get("/memory/sessions/proj/metrics").json()
    last = data["last_request"]
    assert last["prompt_tokens"] == 300 and last["prompt_tokens_reported"] is True
    assert last["kv_cache_reuse"] == pytest.approx(260 / 300, abs=1e-3)
    assert last["context_fill"] == pytest.approx(300 / 4096, abs=1e-3)
    assert data["requests"]["requests"] == 1

    by_model = client.get("/memory/metrics").json()
    assert "llama-3-8b @ 4096" in by_model["models"]
    assert by_model["token_calibration"]["llama-3-8b"] > 1.0  # estimate undercounted

    report = client.get("/memory/sessions/proj/report").text
    assert "Last request" in report and "KV cache reuse" in report


def test_errors_are_logged(make_client, upstream):
    client = make_client()
    upstream.status = 503
    chat(client, [{"role": "user", "content": "hi"}])
    metrics = client.get("/memory/sessions/proj/metrics").json()
    assert metrics["requests"]["error_rate"] == 1.0


def test_streaming_usage_from_llama_server_timings(make_client, upstream):
    client = make_client()
    upstream.timings = {"prompt_n": 10, "cache_n": 90}
    with client.stream("POST", "/v1/chat/completions",
                       json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "q"}]},
                       headers={"X-Memory-Session": "proj"}) as response:
        b"".join(response.iter_bytes())
    last = client.get("/memory/sessions/proj/metrics").json()["last_request"]
    assert last["prompt_tokens"] == 100 and last["kv_cache_reuse"] == 0.9


def test_displacement_metrics_when_history_is_trimmed(make_client, upstream):
    client = make_client(context_tokens=1200, reply_reserve_tokens=200, keep_recent=2)
    history = []
    for i in range(12):
        upstream.reply = f"reply {i} " + "filler " * 60
        history.append({"role": "user", "content": f"question {i} " + "padding " * 60})
        chat(client, history)
        history.append({"role": "assistant", "content": upstream.reply})
    last = client.get("/memory/sessions/proj/metrics").json()["last_request"]
    assert last["dropped_messages"] > 0
    assert 0 < last["displaced"] < 1
    assert last["compression"] > 1


# -- llama.cpp-oriented behaviour -------------------------------------
def test_reasoning_blocks_are_not_stored_or_duplicated(make_client, upstream):
    client = make_client()
    upstream.reply = "<think>let me think about ports</think>Port 8443."
    history = [{"role": "user", "content": "port?"}]
    chat(client, history)
    entries = client.app.state.service.manager("proj").hot_buffer.get_entries()
    assert entries[-1]["content"] == "Port 8443."
    history += [{"role": "assistant", "content": upstream.reply}, {"role": "user", "content": "host?"}]
    chat(client, history)
    assert live_entries(client) == 4
    assert "<think>" not in json.dumps(upstream.requests[-1]["messages"])


def test_cut_point_is_stable_between_turns(make_client, upstream):
    client = make_client(context_tokens=2000, reply_reserve_tokens=200, keep_recent=50)
    history, firsts = [], []
    for i in range(16):
        upstream.reply = f"r{i} " + "x " * 120
        history.append({"role": "user", "content": f"q{i} " + "y " * 120})
        chat(client, history)
        history.append({"role": "assistant", "content": upstream.reply})
        sent = [m for m in upstream.requests[-1]["messages"] if m["role"] != "system"]
        firsts.append(sent[0]["content"].split()[0])
    trimmed = firsts[firsts.index(next(f for f in firsts if f != "q0")):]
    # Once trimming starts the first kept message changes rarely, not every turn.
    changes = sum(1 for a, b in zip(trimmed, trimmed[1:]) if a != b)
    assert changes <= len(trimmed) // 3


def test_split_placement_keeps_system_stable(make_client, upstream):
    client = make_client()
    manager = client.app.state.service.manager("proj")
    manager.add_user_message("the warehouse is in rotterdam")
    manager.compact_hot_to_warm(keep_recent=0)
    manager.session.rolling_summary = ""
    manager.save_session()  # force the fact to come back via retrieval, not the summary

    chat(client, [{"role": "user", "content": "where is the warehouse?"}])
    first_system = upstream.last_system
    assert "<memory_context>" in upstream.last_user and "rotterdam" in upstream.last_user
    assert "rotterdam" not in first_system
    chat(client, [{"role": "user", "content": "unrelated question about lunch"}])
    assert upstream.last_system == first_system  # stable prefix => reusable KV cache


def test_system_placement_option(make_client, upstream):
    client = make_client(memory_placement="system")
    manager = client.app.state.service.manager("proj")
    manager.add_user_message("the warehouse is in rotterdam")
    manager.compact_hot_to_warm(keep_recent=0)
    manager.session.rolling_summary = ""
    manager.save_session()
    chat(client, [{"role": "user", "content": "where is the warehouse?"}])
    assert "rotterdam" in upstream.last_system
    assert upstream.last_user == "where is the warehouse?"


def test_context_auto_detection_from_llama_server_props(tmp_path, upstream):
    upstream.props = {"default_generation_settings": {"n_ctx": 16384}, "total_slots": 1}
    config = ServerConfig(upstream_url="http://upstream.test/v1", db_path=tmp_path / "d.sqlite3",
                          context_tokens=0, upstream_transport=httpx.MockTransport(upstream.handler))
    with TestClient(create_app(config)) as client:
        assert client.get("/health").json()["context_tokens"] == 16384


def test_context_auto_detection_falls_back(tmp_path, upstream):
    config = ServerConfig(upstream_url="http://upstream.test/v1", db_path=tmp_path / "d.sqlite3",
                          context_tokens=0, upstream_transport=httpx.MockTransport(upstream.handler))
    with TestClient(create_app(config)) as client:
        assert client.get("/health").json()["context_tokens"] == 8192


def test_periodic_metrics_dump(make_client, upstream, tmp_path):
    path = tmp_path / "metrics.jsonl"
    client = make_client(metrics_log=path, metrics_interval=3600)
    chat(client, [{"role": "user", "content": "hello"}])
    assert client.portal.call(client.app.state.reporter.flush) == 1
    line = json.loads(path.read_text().splitlines()[-1])
    assert line["session_id"] == "proj" and line["requests"]["requests"] == 1
    assert client.portal.call(client.app.state.reporter.flush) == 0  # nothing new since


def test_report_cli(make_client, upstream, capsys):
    client = make_client()
    chat(client, [{"role": "user", "content": "hello"}], model="qwen")
    db = str(client.app.state.config.db_path)
    metrics_mod.main(["--db", db])
    out = capsys.readouterr().out
    assert "qwen @ 8192: 1 requests" in out
    metrics_mod.main(["--db", db, "--session", "proj"])
    assert "Storage" in capsys.readouterr().out
