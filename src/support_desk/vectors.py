"""Embeddings and pgvector: the semantic half of hybrid retrieval.

``OpenAIEmbeddings`` calls any OpenAI-compatible ``/embeddings`` endpoint. ``HashingEmbedder`` is
a deterministic, offline stand-in for tests and demos (it captures shared words, not meaning).

``VectorStore`` keeps one row per help-center passage in Postgres with a pgvector column and an
HNSW index. ``sync`` re-embeds only passages whose text changed, and removes deleted ones.

``HybridKnowledgeBase`` ranks with BM25 and with vector similarity, fuses the two lists with
reciprocal rank fusion, and keeps passages that clear either relevance bar.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import math
import re
import zlib
from collections.abc import Sequence
from typing import Any, Protocol

import httpx
from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, Engine, Index, MetaData, String, Table, Text, delete, select, text
from sqlalchemy.dialects.postgresql import insert

from teamcore import IntegrationError, close, create_tables, is_postgres
from teamcore import http as team_http

from .knowledge import Hit, KnowledgeBase, Passage


class Embedder(Protocol):
    dimensions: int

    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Bag of hashed words and word pairs, L2-normalised. Deterministic and free."""

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = []
        for value in texts:
            words = re.findall(r"[a-z0-9]+", value.lower())
            vector = [0.0] * self.dimensions
            for token in words + [f"{a} {b}" for a, b in itertools.pairwise(words)]:
                digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                vector[int.from_bytes(digest[:4], "big") % self.dimensions] += (
                    1.0 if digest[4] & 1 else -1.0
                )
            norm = math.sqrt(sum(v * v for v in vector)) or 1.0
            vectors.append([v / norm for v in vector])
        return vectors


class OpenAIEmbeddings:
    def __init__(
        self,
        model: str,
        dimensions: int,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        batch_size: int = 64,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model, self.dimensions, self.batch_size = model, dimensions, batch_size
        self.url = f"{base_url.rstrip('/')}/embeddings"
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.AsyncClient(timeout=60, headers=headers)
        self._owns_client = client is None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            response = await team_http.request(
                self._client,
                "POST",
                self.url,
                service="embeddings",
                idempotent=True,  # embedding the same text twice changes nothing
                json={"model": self.model, "input": batch, "dimensions": self.dimensions},
            )
            data = sorted(response.json().get("data", []), key=lambda d: d.get("index", 0))
            if len(data) != len(batch):
                raise IntegrationError("embeddings", f"asked for {len(batch)}, got {len(data)}")
            for item in data:
                vector = item.get("embedding")
                if not isinstance(vector, list) or len(vector) != self.dimensions:
                    raise IntegrationError("embeddings", "embedding has the wrong size")
                vectors.append([float(v) for v in vector])
        return vectors


def _table(dimensions: int) -> tuple[MetaData, Table]:
    metadata = MetaData()
    table = Table(
        "kb_passages",
        metadata,
        Column("id", String(200), primary_key=True),
        Column("title", Text, nullable=False),
        Column("text", Text, nullable=False),
        Column("source", Text, nullable=False),
        Column("content_hash", String(64), nullable=False),
        Column("embedding", Vector(dimensions), nullable=False),
        Index(
            "kb_passages_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )
    return metadata, table


_EXTENSION_LOCK = zlib.crc32(b"pgvector extension")


def _hash(passage: Passage) -> str:
    return hashlib.sha256(f"{passage.title}\n{passage.text}".encode()).hexdigest()


class VectorStore:
    def __init__(self, engine: Engine, embedder: Embedder) -> None:
        if not is_postgres(engine):
            raise ValueError("the vector store needs Postgres with the pgvector extension")
        self.engine = engine
        self.embedder = embedder
        self.metadata, self.table = _table(embedder.dimensions)
        with engine.begin() as conn:
            # Concurrent CREATE EXTENSION IF NOT EXISTS can still collide, so workers starting
            # together take turns.
            conn.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": _EXTENSION_LOCK})
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            stored = conn.execute(
                text(
                    "SELECT format_type(atttypid, atttypmod) FROM pg_attribute"
                    " WHERE attrelid = to_regclass('kb_passages') AND attname = 'embedding'"
                    " AND NOT attisdropped"
                )
            ).scalar()
            if stored is not None and stored != f"vector({embedder.dimensions})":
                # The table is a cache of the help center. Vectors of another size can't be
                # compared with the new ones (every search would fail), so start it again;
                # the next sync embeds every page.
                conn.execute(text("DROP TABLE kb_passages"))
        create_tables(self.metadata, engine)

    async def aclose(self) -> None:
        await close(self.embedder)

    async def sync(self, passages: Sequence[Passage]) -> dict[str, int]:
        stored = await asyncio.to_thread(self._hashes)
        changed = [p for p in passages if stored.get(p.id) != _hash(p)]
        removed = set(stored) - {p.id for p in passages}
        vectors = (
            await self.embedder.embed([f"{p.title}\n{p.text}" for p in changed]) if changed else []
        )
        await asyncio.to_thread(self._write, changed, vectors, removed)
        return {"embedded": len(changed), "removed": len(removed), "total": len(passages)}

    def _hashes(self) -> dict[str, str]:
        with self.engine.connect() as conn:
            rows = conn.execute(select(self.table.c.id, self.table.c.content_hash)).all()
        return {row.id: row.content_hash for row in rows}

    def _write(self, changed: list[Passage], vectors: list[list[float]], removed: set[str]) -> None:
        with self.engine.begin() as conn:
            for passage, vector in zip(changed, vectors, strict=True):
                row: dict[str, Any] = {
                    "id": passage.id,
                    "title": passage.title,
                    "text": passage.text,
                    "source": passage.source,
                    "content_hash": _hash(passage),
                    "embedding": vector,
                }
                statement = insert(self.table).values(**row)
                conn.execute(
                    statement.on_conflict_do_update(
                        index_elements=[self.table.c.id],
                        set_={k: statement.excluded[k] for k in row if k != "id"},
                    )
                )
            if removed:
                conn.execute(delete(self.table).where(self.table.c.id.in_(removed)))

    async def nearest(self, query: str, k: int) -> list[tuple[str, float]]:
        (vector,) = await self.embedder.embed([query])
        return await asyncio.to_thread(self._nearest, vector, k)

    def _nearest(self, vector: list[float], k: int) -> list[tuple[str, float]]:
        distance = self.table.c.embedding.cosine_distance(vector)
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(self.table.c.id, (1 - distance).label("similarity"))
                .order_by(distance)
                .limit(k)
            ).all()
        return [(row.id, float(row.similarity)) for row in rows]


class HybridKnowledgeBase:
    """BM25 plus vector similarity, fused with reciprocal rank fusion (k=60)."""

    def __init__(
        self,
        keywords: KnowledgeBase,
        vectors: VectorStore,
        *,
        min_similarity: float = 0.35,
        rrf_k: int = 60,
    ) -> None:
        self.keywords = keywords
        self.vectors = vectors
        self.min_similarity = min_similarity
        self.rrf_k = rrf_k
        self._passages = {p.id: p for p in keywords.passages}

    async def aclose(self) -> None:
        await self.vectors.aclose()

    async def search(self, query: str, k: int = 4) -> list[Hit]:
        depth = max(k * 3, 10)
        keyword_hits = self.keywords.rank(query, depth)
        vector_hits = await self.vectors.nearest(query, depth)
        fused: dict[str, float] = {}
        relevant: set[str] = set()
        for rank, hit in enumerate(keyword_hits):
            fused[hit.passage.id] = fused.get(hit.passage.id, 0) + 1 / (self.rrf_k + rank + 1)
            if hit.score >= self.keywords.min_score:
                relevant.add(hit.passage.id)
        for rank, (passage_id, similarity) in enumerate(vector_hits):
            fused[passage_id] = fused.get(passage_id, 0) + 1 / (self.rrf_k + rank + 1)
            if similarity >= self.min_similarity:
                relevant.add(passage_id)
        ranked = sorted(
            (pid for pid in fused if pid in relevant and pid in self._passages),
            key=lambda pid: (-fused[pid], pid),
        )
        return [Hit(self._passages[pid], round(fused[pid], 6)) for pid in ranked[:k]]
