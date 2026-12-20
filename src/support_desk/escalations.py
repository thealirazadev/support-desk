"""The queue a support person works from. Every escalation lands here with its summary."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .models import Escalation, Ticket, Triage

_SCHEMA = """
CREATE TABLE IF NOT EXISTS escalations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id TEXT NOT NULL UNIQUE,
    customer_email TEXT NOT NULL,
    topic TEXT NOT NULL,
    urgency TEXT NOT NULL,
    reason TEXT NOT NULL,
    summary TEXT NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open'
)
"""


class EscalationQueue:
    def __init__(self, path: str | Path = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_SCHEMA)

    def close(self) -> None:
        self._conn.close()

    def add(self, ticket: Ticket, triage: Triage, reason: str, summary: Escalation) -> int:
        """Idempotent per ticket: a retried ticket returns the existing escalation."""
        self._conn.execute(
            "INSERT OR IGNORE INTO escalations (ticket_id, customer_email, topic, urgency, reason,"
            " summary, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                ticket.id,
                ticket.customer_email,
                triage.topic,
                triage.urgency,
                reason,
                summary.model_dump_json(),
                datetime.now(UTC).isoformat(timespec="seconds"),
            ),
        )
        row = self._conn.execute(
            "SELECT id FROM escalations WHERE ticket_id = ?", (ticket.id,)
        ).fetchone()
        return int(row["id"])

    def open(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM escalations WHERE status = 'open' ORDER BY"
            " CASE urgency WHEN 'urgent' THEN 0 WHEN 'high' THEN 1 WHEN 'normal' THEN 2 ELSE 3 END,"
            " id"
        ).fetchall()
        return [{**dict(r), "summary": json.loads(r["summary"])} for r in rows]
