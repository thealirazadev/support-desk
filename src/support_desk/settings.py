"""Runtime settings from the environment.

``DATABASE_URL`` (SQLite path or Postgres URL), ``SUPPORT_*`` for the desk, ``SHOPIFY_*`` for
orders, ``EMBEDDINGS_*`` for hybrid retrieval, ``LLM_*`` for the model, ``TRACE_FILE``. Secrets can
come from files: ``SUPPORT_API_TOKEN_FILE``, ``SHOPIFY_ACCESS_TOKEN_FILE``, ``LLM_API_KEY_FILE``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from sqlalchemy import Engine

from teamcore import JSONLExporter, LLMSettings, Tracer, database_url, make_engine, require, secret

from .actions import JSONOrderSystem, OrderSystem, ShopifyOrderSystem
from .escalations import EscalationQueue
from .knowledge import KnowledgeBase, Retriever
from .pipeline import DeskConfig, SupportDesk
from .vectors import Embedder, HybridKnowledgeBase, OpenAIEmbeddings, VectorStore

DATA = Path(__file__).resolve().parents[2] / "data"


class Settings(BaseModel):
    database_url: str = "var/support.db"
    kb_dir: Path = DATA / "help-center"
    orders: Literal["file", "shopify"] = "file"
    orders_file: Path = DATA / "orders.json"
    shopify_shop: str = ""
    shopify_api_version: str = "2025-10"
    retrieval: Literal["bm25", "hybrid"] = "bm25"
    embeddings_model: str = "text-embedding-3-small"
    embeddings_dimensions: int = 1536
    embeddings_base_url: str = ""
    min_retrieval_score: float = 1.0
    min_similarity: float = 0.35
    max_model_calls: int = 8
    rate_limit: int = 60
    trace_file: Path | None = Path("var/traces.jsonl")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        values: dict[str, object] = {}
        for name in cls.model_fields:
            if raw := env.get(f"SUPPORT_{name.upper()}"):
                values[name] = raw
        if raw := env.get("SHOPIFY_SHOP"):
            values["shopify_shop"] = raw
        if raw := env.get("SHOPIFY_API_VERSION"):
            values["shopify_api_version"] = raw
        for name in ("model", "dimensions", "base_url"):
            if raw := env.get(f"EMBEDDINGS_{name.upper()}"):
                values[f"embeddings_{name}"] = raw
        if "TRACE_FILE" in env:
            values["trace_file"] = env["TRACE_FILE"] or None
        values["database_url"] = database_url(str(values.get("database_url", cls().database_url)))
        return cls.model_validate(values)


def build_orders(settings: Settings) -> OrderSystem:
    if settings.orders == "shopify":
        if not settings.shopify_shop:
            raise ValueError("SUPPORT_ORDERS=shopify needs SHOPIFY_SHOP")
        return ShopifyOrderSystem(
            settings.shopify_shop,
            require("SHOPIFY_ACCESS_TOKEN"),
            api_version=settings.shopify_api_version,
        )
    return JSONOrderSystem(settings.orders_file)


def build_embedder(settings: Settings, llm: LLMSettings) -> Embedder:
    return OpenAIEmbeddings(
        settings.embeddings_model,
        settings.embeddings_dimensions,
        base_url=settings.embeddings_base_url or llm.base_url,
        api_key=secret("EMBEDDINGS_API_KEY")
        or (llm.api_key.get_secret_value() if llm.api_key else None),
    )


def build_retriever(settings: Settings, engine: Engine, llm: LLMSettings) -> Retriever:
    keywords = KnowledgeBase.from_dir(settings.kb_dir, settings.min_retrieval_score)
    if settings.retrieval == "bm25":
        return keywords
    store = VectorStore(engine, build_embedder(settings, llm))
    return HybridKnowledgeBase(keywords, store, min_similarity=settings.min_similarity)


def build_desk(settings: Settings, llm_settings: LLMSettings | None = None) -> SupportDesk:
    llm = llm_settings or LLMSettings.from_env()
    engine = make_engine(settings.database_url)
    exporters = [JSONLExporter(settings.trace_file)] if settings.trace_file else []
    return SupportDesk(
        llm.build(),
        build_retriever(settings, engine, llm),
        build_orders(settings),
        EscalationQueue(engine),
        tracer=Tracer(*exporters, service="support-desk"),
        config=DeskConfig(max_model_calls=settings.max_model_calls),
    )
