"""Optional semantic retrieval: embedders and a SQLite-backed vector store.

Embeddings are optional. Without them retrieval is purely lexical (FTS5). With
them, warm sections and cold chunks also get a vector when they are indexed, and
retrieval blends lexical coverage with semantic similarity, so a query like
"what did we decide?" can find "Decision: use Postgres".

Vectors are L2-normalised float32 blobs, so cosine similarity is a dot product.
Search is brute force over one session's vectors, using numpy when it is
installed and pure Python otherwise (fine up to tens of thousands of chunks).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import statistics
import threading
import time
from array import array
from collections import OrderedDict
from operator import mul
from typing import Any, Callable, Literal, Protocol, Sequence
from urllib.request import Request, urlopen

try:  # optional acceleration
    import numpy as _np
except ImportError:  # pragma: no cover - depends on environment
    _np = None

from .db import MemoryDatabase

log = logging.getLogger(__name__)

Kind = Literal["document", "query"]


class Embedder(Protocol):
    """Anything that turns texts into vectors. ``model`` names the vector space."""

    model: str

    def embed(self, texts: list[str], kind: Kind = "document") -> list[list[float]]: ...


class FunctionEmbedder:
    """Adapt a plain ``fn(text) -> vector`` callable (the older ``embed_fn`` API)."""

    def __init__(self, fn: Callable[[str], Sequence[float]], model: str = "custom"):
        self.fn = fn
        self.model = model

    def embed(self, texts: list[str], kind: Kind = "document") -> list[list[float]]:
        return [list(self.fn(text)) for text in texts]


class OpenAIEmbedder:
    """Client for any OpenAI-compatible ``/v1/embeddings`` endpoint.

    Works with Ollama (``nomic-embed-text``, ``bge-m3``, ...), llama-server started
    with ``--embeddings`` (and a pooling model), LM Studio, vLLM, and OpenAI.
    Some models expect task prefixes, e.g. nomic-embed-text wants
    ``query_prefix="search_query: "`` and ``document_prefix="search_document: "``.
    Results are cached by text, so re-embedding identical text is free.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434/v1",
        model: str = "nomic-embed-text",
        api_key: str | None = None,
        timeout: float = 30.0,
        batch_size: int = 32,
        max_chars: int = 8000,
        query_prefix: str = "",
        document_prefix: str = "",
        cache_size: int = 512,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.batch_size = max(1, batch_size)
        self.max_chars = max_chars
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()

    def _prepare(self, text: str, kind: Kind) -> str:
        prefix = self.query_prefix if kind == "query" else self.document_prefix
        return prefix + text[: self.max_chars]

    def embed(self, texts: list[str], kind: Kind = "document") -> list[list[float]]:
        prepared = [self._prepare(t, kind) for t in texts]
        keys = [hashlib.sha256(p.encode("utf-8")).hexdigest() for p in prepared]
        results: dict[str, list[float]] = {}
        with self._lock:
            for key in keys:
                if key in self._cache:
                    self._cache.move_to_end(key)
                    results[key] = self._cache[key]
        missing = [(k, p) for k, p in zip(keys, prepared) if k not in results]
        missing = list(dict(missing).items())  # dedupe identical texts
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start : start + self.batch_size]
            vectors = self._request([p for _, p in batch])
            with self._lock:
                for (key, _), vector in zip(batch, vectors):
                    results[key] = vector
                    self._cache[key] = vector
                    while len(self._cache) > self._cache_size:
                        self._cache.popitem(last=False)
        return [results[key] for key in keys]

    def _request(self, inputs: list[str]) -> list[list[float]]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            f"{self.base_url}/embeddings",
            data=json.dumps({"model": self.model, "input": inputs}).encode(),
            headers=headers,
        )
        with urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read().decode())
        data = payload.get("data")
        if not isinstance(data, list) or len(data) != len(inputs):
            raise ValueError("embedding response did not match the request")
        data = sorted(data, key=lambda item: item.get("index", 0))
        vectors = [item.get("embedding") for item in data]
        if not all(isinstance(v, list) and v for v in vectors):
            raise ValueError("embedding response contained no vectors")
        return vectors


# -- vector math ---------------------------------------------------------
def normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    if not norm or norm != norm:
        raise ValueError("cannot normalise a zero or NaN vector")
    return [x / norm for x in vector]


def pack(vector: Sequence[float]) -> bytes:
    return array("f", normalize(vector)).tobytes()


def unpack(blob: bytes) -> array:
    values = array("f")
    values.frombytes(blob)
    return values


class SemanticScale:
    """Map raw cosine similarity to a 0..1 relevance.

    Embedding models disagree about what "unrelated" looks like (some put
    unrelated text at 0.1, others at 0.6), so the baseline is the median
    similarity of the query to the session's documents once there are enough of
    them, and ``floor`` otherwise. Similarity ``span`` above the baseline maps to 1.0.
    """

    def __init__(self, floor: float = 0.3, span: float = 0.35, min_docs_for_median: int = 8):
        self.floor = floor
        self.span = span
        self.min_docs_for_median = min_docs_for_median

    def scorer(self, all_similarities: Sequence[float]) -> Callable[[float], float]:
        baseline = self.floor
        if len(all_similarities) >= self.min_docs_for_median:
            baseline = max(self.floor, statistics.median(all_similarities))
        span = self.span

        def score(similarity: float) -> float:
            return max(0.0, min(1.0, (similarity - baseline) / span))

        return score


class VectorStore:
    """Vectors for warm sections (``kind='warm'``) and cold chunks (``kind='cold'``)."""

    def __init__(self, database: MemoryDatabase):
        self.db = database
        self._cache: dict[tuple[str, str, str], tuple[tuple[int, int], list[str], Any]] = {}
        self._cache_lock = threading.Lock()

    def put(self, owner_kind: str, owner_id: str, session_id: str, model: str, vector: Sequence[float]) -> None:
        blob = pack(vector)
        with self.db.transaction() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO embeddings (owner_kind, owner_id, session_id, model, dim, vector, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (owner_kind, owner_id, session_id, model, len(vector), blob, time.time()),
            )

    def delete(self, owner_kind: str, owner_ids: list[str]) -> None:
        if not owner_ids:
            return
        with self.db.transaction() as conn:
            for owner_id in owner_ids:
                conn.execute("DELETE FROM embeddings WHERE owner_kind = ? AND owner_id = ?", (owner_kind, owner_id))

    def count(self, session_id: str, model: str | None = None) -> int:
        sql = "SELECT COUNT(*) FROM embeddings WHERE session_id = ?"
        params: list[Any] = [session_id]
        if model:
            sql += " AND model = ?"
            params.append(model)
        return self.db.conn.execute(sql, params).fetchone()[0]

    def missing(self, session_id: str, model: str, limit: int = 64) -> list[tuple[str, str, str]]:
        """(owner_kind, owner_id, text) for sections/chunks lacking a vector from ``model``."""
        rows = self.db.conn.execute(
            """SELECT 'warm' AS kind, w.section_id AS id, w.content AS text FROM warm_sections w
                 LEFT JOIN embeddings e ON e.owner_kind = 'warm' AND e.owner_id = w.section_id AND e.model = ?
                 WHERE w.session_id = ? AND e.owner_id IS NULL
               UNION ALL
               SELECT 'cold', c.chunk_id, c.content FROM cold_chunks c
                 LEFT JOIN embeddings e ON e.owner_kind = 'cold' AND e.owner_id = c.chunk_id AND e.model = ?
                 WHERE c.session_id = ? AND e.owner_id IS NULL
               LIMIT ?""",
            (model, session_id, model, session_id, limit),
        )
        return [(row["kind"], row["id"], row["text"]) for row in rows]

    def similarities(self, owner_kind: str, session_id: str, model: str, query: Sequence[float]) -> dict[str, float]:
        """Cosine similarity of ``query`` to every stored vector of this kind/session/model."""
        ids, matrix = self._load(owner_kind, session_id, model)
        if not ids:
            return {}
        q = normalize(query)
        if _np is not None:
            sims = matrix @ _np.asarray(q, dtype=_np.float32)
            return {owner_id: float(s) for owner_id, s in zip(ids, sims)}
        q_arr = array("f", q)
        out = {}
        for owner_id, vec in zip(ids, matrix):
            out[owner_id] = sum(map(mul, vec, q_arr)) if len(vec) == len(q_arr) else 0.0
        return out

    def _load(self, owner_kind: str, session_id: str, model: str) -> tuple[list[str], Any]:
        conn = self.db.conn
        version = tuple(
            conn.execute(
                """SELECT COUNT(*), COALESCE(MAX(rowid), 0) FROM embeddings
                   WHERE owner_kind = ? AND session_id = ? AND model = ?""",
                (owner_kind, session_id, model),
            ).fetchone()
        )
        key = (owner_kind, session_id, model)
        with self._cache_lock:
            cached = self._cache.get(key)
            if cached and cached[0] == version:
                return cached[1], cached[2]
        rows = conn.execute(
            "SELECT owner_id, vector FROM embeddings WHERE owner_kind = ? AND session_id = ? AND model = ?",
            (owner_kind, session_id, model),
        ).fetchall()
        vectors = [unpack(row["vector"]) for row in rows]
        dims = {len(v) for v in vectors}
        if len(dims) > 1:  # mixed dimensions under one model name: keep the majority
            common = max(dims, key=lambda d: sum(1 for v in vectors if len(v) == d))
            rows, vectors = zip(*[(r, v) for r, v in zip(rows, vectors) if len(v) == common]) if vectors else ([], [])
        ids = [row["owner_id"] for row in rows]
        matrix: Any = vectors
        if _np is not None and vectors:
            matrix = _np.vstack([_np.frombuffer(v.tobytes(), dtype=_np.float32) for v in vectors])
        with self._cache_lock:
            self._cache[key] = (version, ids, matrix)
        return ids, matrix
