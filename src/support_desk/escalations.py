"""The queue a support person works from, and the log of every ticket's resolution.

Every escalation lands here with its summary. Every resolution (answer, action or escalation) is
recorded by ticket id, so a ticket sent twice (a client retry, a duplicate webhook) gets the
same answer back without running the agents again; the same id from a different customer is
refused rather than answered with the first customer's reply. Adding the same ticket twice
returns the existing escalation.

Stored with SQLAlchemy, so the same code runs on SQLite (one host) and Postgres (shared by every
API replica).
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
from teamcore.schema import ensure

from .models import Escalation, Resolution, Ticket, Triage
from .schema import DESK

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
    Column("status", String(16), nullable=False, default="open", index=True),
    Column("resolved_by", String(200)),
    Column("resolved_at", String(40)),
)

resolutions = Table(
    "resolutions",
    metadata,
    Column("ticket_id", String(64), primary_key=True),
    Column("resolution", Text, nullable=False),
    Column("created_at", String(40), nullable=False),
)

_URGENCY = case(
    {"urgent": 0, "high": 1, "normal": 2},
    value=escalations.c.urgency,
    else_=3,
)


class TicketConflict(Exception):
    """The ticket id was already resolved for a different customer."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class EscalationQueue:
    def __init__(self, database: Engine | str | Path | None = None) -> None:
        self.engine, self._owned = coerce_engine(database)
        ensure(self.engine, DESK)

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

    def open(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        """Open escalations, most urgent first, a page at a time."""
        query = (
            select(escalations)
            .where(escalations.c.status == "open")
            .order_by(_URGENCY, escalations.c.id)
            .limit(limit)
            .offset(offset)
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

    def resolution(self, ticket_id: str, customer_email: str | None = None) -> Resolution | None:
        """The resolution already given to this ticket, if any. With ``customer_email``, a ticket
        id that was resolved for another customer raises ``TicketConflict`` instead of handing
        over that customer's reply."""
        with self.engine.connect() as conn:
            raw = conn.execute(
                select(resolutions.c.resolution).where(resolutions.c.ticket_id == ticket_id)
            ).scalar_one_or_none()
        if raw is None:
            return None
        stored = json.loads(raw)
        owner = stored.pop("customer_email", None)
        if customer_email and owner and owner.casefold() != customer_email.casefold():
            raise TicketConflict(f"ticket {ticket_id} was resolved for another customer")
        return Resolution.model_validate(stored)

    def record(self, resolution: Resolution, customer_email: str) -> Resolution:
        """Store a ticket's resolution; if another worker stored one first, return that one."""
        stored = {**resolution.model_dump(mode="json"), "customer_email": customer_email}
        try:
            with self.engine.begin() as conn:
                conn.execute(
                    resolutions.insert().values(
                        ticket_id=resolution.ticket_id,
                        resolution=json.dumps(stored),
                        created_at=_now(),
                    )
                )
        except IntegrityError:
            found = self.resolution(resolution.ticket_id, customer_email)
            assert found is not None
            return found
        return resolution
