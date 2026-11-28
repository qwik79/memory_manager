"""Semantic retrieval: hybrid scoring, failure handling, backfill, and the HTTP embedder."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from memory_manager import embeddings as emb
from memory_manager.embeddings import OpenAIEmbedder, SemanticScale, VectorStore
from memory_manager.storage import tokenize

CONCEPTS = [
    {"decide", "decided", "decision", "chose", "choose", "picked"},
    {"database", "db", "postgres", "postgresql", "sql"},
    {"weather", "rain", "sunny", "forecast"},
    {"lunch", "food", "pizza", "eat"},
    {"deploy", "deployment", "kubernetes", "release"},
]


class ConceptEmbedder:
    """Toy embedder: one dimension per concept, plus a small bias dimension."""

    model = "concepts-v1"

    def __init__(self):
        self.calls = 0
        self.fail = False

    def embed(self, texts, kind="document"):
        self.calls += 1
        if self.fail:
            raise ConnectionError("embedding server down")
        out = []
        for text in texts:
            words = set(tokenize(text))
            out.append([float(len(words & c)) for c in CONCEPTS] + [0.1])
        return out


@pytest.fixture
def embedder():
    return ConceptEmbedder()


def seed(manager):
    manager.add_user_message("Decision: we will use Postgres for storage.")
    manager.compact_hot_to_warm(keep_recent=0)
    manager.add_user_message("It might rain tomorrow, the forecast says.")
    manager.compact_hot_to_warm(keep_recent=0)
    manager.add_user_message("Pizza for lunch again.")
    manager.compact_hot_to_warm(keep_recent=0)


def test_semantic_recall_without_shared_words(make_manager, embedder):
    manager = make_manager(embedder=embedder)
    seed(manager)
    query = "what did we choose for the db?"
    # Lexical search alone (same session, no embedder) cannot connect
    # "choose"/"db" to "Decision"/"Postgres".
    lexical_only = make_manager(manager.session_id)
    assert lexical_only.stats()["warm_sections"] == 3
    assert lexical_only.refresh_context(query) == []

    results = manager.refresh_context(query)
    assert results and "Postgres" in results[0].content
    assert results[0].metadata["semantic"] > results[0].metadata["lexical"]
    assert manager.last_retrieval["semantic"] is True
    assert all("Pizza" not in r.content for r in results)


def test_semantics_never_lower_a_lexical_match(make_manager, embedder):
    plain = make_manager("plain")
    semantic = make_manager("sem", embedder=embedder)
    for manager in (plain, semantic):
        manager.add_user_message("the cache uses redis")
        manager.compact_hot_to_warm(keep_recent=0)
    a = plain.refresh_context("redis cache")[0].relevance
    b = semantic.refresh_context("redis cache")[0].relevance
    assert b >= a - 1e-6  # equal up to the recency nudge measured at slightly different times


def test_embedding_outage_falls_back_to_lexical_and_backfills(make_manager, embedder):
    manager = make_manager(embedder=embedder)
    embedder.fail = True
    manager.add_user_message("Decision: we will use Postgres for storage.")
    manager.compact_hot_to_warm(keep_recent=0)  # must not raise
    assert manager.vectors.count(manager.session_id) == 0
    assert manager.refresh_context("postgres storage")  # lexical still works
    assert manager.last_retrieval.get("error") == "ConnectionError"

    embedder.fail = False
    assert manager.backfill_embeddings() >= 2  # warm section + its cold chunk
    assert manager.backfill_embeddings() == 0
    assert manager.refresh_context("which db did we choose")


def test_switching_embedding_model_triggers_backfill(make_manager, embedder):
    manager = make_manager(embedder=embedder)
    seed(manager)
    before = manager.vectors.count(manager.session_id)
    embedder.model = "concepts-v2"
    assert manager.backfill_embeddings(limit=1000) == before
    assert manager.refresh_context("what did we choose for the db?")


def test_rebuild_drops_stale_chunk_vectors(make_manager, embedder):
    manager = make_manager(embedder=embedder)
    seed(manager)
    count = manager.vectors.count(manager.session_id)
    manager.rebuild_cold_index()
    assert manager.vectors.count(manager.session_id) == count


def test_embed_fn_shorthand_still_supported(make_manager, embedder):
    manager = make_manager(embed_fn=lambda text: embedder.embed([text])[0])
    seed(manager)
    assert manager.refresh_context("what did we choose for the db?")


def test_pure_python_and_numpy_paths_agree(make_manager, embedder, monkeypatch):
    manager = make_manager(embedder=embedder)
    seed(manager)
    query = embedder.embed(["choose a db"])[0]
    with_backend = manager.vectors.similarities("warm", manager.session_id, embedder.model, query)
    monkeypatch.setattr(emb, "_np", None)
    pure = VectorStore(manager.db).similarities("warm", manager.session_id, embedder.model, query)
    assert with_backend.keys() == pure.keys()
    for key in pure:
        assert abs(with_backend[key] - pure[key]) < 1e-5


def test_semantic_scale_uses_median_baseline():
    scale = SemanticScale(floor=0.1, span=0.3, min_docs_for_median=3)
    score = scale.scorer([0.6, 0.62, 0.61, 0.95])  # anisotropic model: unrelated ~0.6
    assert score(0.61) < 0.05
    assert score(0.95) > 0.9
    assert SemanticScale(floor=0.3, span=0.35).scorer([0.9])(0.3) == 0.0


def test_vectors_reject_zero_vectors(make_manager):
    manager = make_manager()
    with pytest.raises(ValueError):
        manager.vectors.put("warm", "x", manager.session_id, "m", [0.0, 0.0])


@pytest.fixture
def embedding_server():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append({"path": self.path, "body": body, "auth": self.headers.get("Authorization")})
            data = [{"index": i, "embedding": [float(len(t)), 1.0]} for i, t in enumerate(body["input"])]
            out = json.dumps({"object": "list", "data": list(reversed(data))}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1", requests
    server.shutdown()


def test_openai_embedder_batches_orders_caches_and_prefixes(embedding_server):
    url, requests = embedding_server
    embedder = OpenAIEmbedder(url, model="m", api_key="k", batch_size=2,
                              query_prefix="search_query: ", document_prefix="search_document: ")
    vectors = embedder.embed(["a", "bb", "ccc"])
    assert [v[0] for v in vectors] == [len("search_document: a"), len("search_document: bb"),
                                       len("search_document: ccc")]
    assert len(requests) == 2  # batch_size=2
    assert requests[0]["path"] == "/v1/embeddings" and requests[0]["auth"] == "Bearer k"
    embedder.embed(["a", "bb"])
    assert len(requests) == 2  # served from cache
    embedder.embed(["a"], kind="query")
    assert requests[-1]["body"]["input"] == ["search_query: a"]
