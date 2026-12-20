"""Runtime settings from the environment (``SUPPORT_*``, ``LLM_*``, ``TRACE_FILE``)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel

from teamcore import JSONLExporter, LLMSettings, Tracer

from .actions import JSONOrderSystem
from .escalations import EscalationQueue
from .knowledge import KnowledgeBase
from .pipeline import DeskConfig, SupportDesk

DATA = Path(__file__).resolve().parents[2] / "data"


class Settings(BaseModel):
    kb_dir: Path = DATA / "help-center"
    orders_file: Path = DATA / "orders.json"
    db: Path = Path("var/support.db")
    trace_file: Path | None = Path("var/traces.jsonl")
    min_retrieval_score: float = 1.0
    max_model_calls: int = 8

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        values: dict[str, object] = {}
        for name in cls.model_fields:
            if raw := env.get(f"SUPPORT_{name.upper()}"):
                values[name] = raw
        if "TRACE_FILE" in env:
            values["trace_file"] = env["TRACE_FILE"] or None
        return cls.model_validate(values)


def build_desk(settings: Settings, llm_settings: LLMSettings | None = None) -> SupportDesk:
    exporters = [JSONLExporter(settings.trace_file)] if settings.trace_file else []
    return SupportDesk(
        (llm_settings or LLMSettings.from_env()).build(),
        KnowledgeBase.from_dir(settings.kb_dir),
        JSONOrderSystem(settings.orders_file),
        EscalationQueue(settings.db),
        tracer=Tracer(*exporters, service="support-desk"),
        config=DeskConfig(
            min_retrieval_score=settings.min_retrieval_score,
            max_model_calls=settings.max_model_calls,
        ),
    )
