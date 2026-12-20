"""The queue a support person works from. Every escalation lands here with its summary.

Stored with SQLAlchemy, so the same code runs on SQLite (one host) and Postgres (shared by every
API replica). Adding the same ticket twice returns the existing escalation.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Column,
    Engine,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    case,
    select,
    update,
)
from sqlalchemy.exc import IntegrityError

from teamcore import coerce_engine

from .models import Escalation, Ticket, Triage

metadata = MetaData()
escalations = Table(
    "escalations",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("ticket_id", String(64), nullable=False, unique=True),
    Column("customer_email", String(320), nullable=False),
    Column("topic", String(32), nullable=False),
    Column("urgency", String(16), nullable=False),
    Column("reason", Text, nullable=False),
    Column("summary", Text, nullable=False),
    Column("created_at", String(40), nullable=False),
    Column("status", String(16), nullable=False, default="open"),
    Column("resolved_by", String(200)),
    Column("resolved_at", String(40)),
)

_URGENCY = case(
    {"urgent": 0, "high": 1, "normal": 2},
    value=escalations.c.urgency,
    else_=3,
)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class EscalationQueue:
    def __init__(self, database: Engine | str | Path | None = None) -> None:
        self.engine, self._owned = coerce_engine(database)
        metadata.create_all(self.engine)

    def close(self) -> None:
        if self._owned:
            self.engine.dispose()

    def _find(self, ticket_id: str) -> int | None:
        with self.engine.connect() as conn:
            found = conn.execute(
                select(escalations.c.id).where(escalations.c.ticket_id == ticket_id)
            ).scalar_one_or_none()
        return None if found is None else int(found)

    def add(self, ticket: Ticket, triage: Triage, reason: str, summary: Escalation) -> int:
        """Idempotent per ticket: a retried ticket returns the existing escalation."""
        if (existing := self._find(ticket.id)) is not None:
            return existing
        try:
            with self.engine.begin() as conn:
                result = conn.execute(
                    escalations.insert().values(
                        ticket_id=ticket.id,
                        customer_email=ticket.customer_email,
                        topic=triage.topic.value,
                        urgency=triage.urgency.value,
                        reason=reason,
                        summary=summary.model_dump_json(),
                        created_at=_now(),
                        status="open",
                    )
                )
                key = result.inserted_primary_key
                assert key is not None
                return int(key[0])
        except IntegrityError:  # another worker added the same ticket first
            found = self._find(ticket.id)
            assert found is not None
            return found

    def open(self) -> list[dict[str, Any]]:
        query = (
            select(escalations)
            .where(escalations.c.status == "open")
            .order_by(_URGENCY, escalations.c.id)
        )
        with self.engine.connect() as conn:
            rows = conn.execute(query).mappings().all()
        return [{**dict(r), "summary": json.loads(r["summary"])} for r in rows]

    def resolve(self, escalation_id: int, by: str) -> bool:
        with self.engine.begin() as conn:
            updated = conn.execute(
                update(escalations)
                .where(escalations.c.id == escalation_id)
                .where(escalations.c.status == "open")
                .values(status="resolved", resolved_by=by, resolved_at=_now())
            ).rowcount
        return updated == 1
