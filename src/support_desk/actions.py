"""Read-only actions the action agent may ask for, and the checks around them.

The model only picks a tool name and an order id. Code decides whether the tool is on the
allowlist and whether the order belongs to the customer who wrote in; it never sees another
customer's order. Refunds, cancellations and address changes are not tools at all: they go to a
person.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


class ActionRefused(Exception):
    """The requested action is not allowed for this ticket. The ticket is escalated."""


@dataclass(frozen=True)
class Order:
    id: str
    customer_email: str
    status: str
    items: list[str]
    total: float
    carrier: str | None = None
    tracking_number: str | None = None
    estimated_delivery: str | None = None


class OrderSystem(Protocol):
    def get_order(self, order_id: str) -> Order | None: ...


class JSONOrderSystem:
    """Orders from a JSON file; stands in for the order API in the demo and tests."""

    def __init__(self, path: str | Path) -> None:
        raw: list[dict[str, Any]] = json.loads(Path(path).read_text(encoding="utf-8"))
        self._orders = {o["id"].upper(): Order(**o) for o in raw}

    def get_order(self, order_id: str) -> Order | None:
        return self._orders.get(order_id.strip().upper())


def _status(order: Order) -> dict[str, Any]:
    return {
        "order_id": order.id,
        "status": order.status,
        "items": order.items,
        "estimated_delivery": order.estimated_delivery,
    }


def _tracking(order: Order) -> dict[str, Any]:
    return {
        "order_id": order.id,
        "status": order.status,
        "carrier": order.carrier,
        "tracking_number": order.tracking_number,
        "estimated_delivery": order.estimated_delivery,
    }


TOOLS = {"get_order_status": _status, "get_tracking": _tracking}


def run_action(
    orders: OrderSystem, tool: str, order_id: str, customer_email: str
) -> dict[str, Any]:
    if tool not in TOOLS:
        raise ActionRefused(f"tool {tool!r} is not allowed")
    order = orders.get_order(order_id)
    # Same message whether the order is missing or someone else's, so the reply leaks nothing.
    if order is None or order.customer_email.lower() != customer_email.lower():
        raise ActionRefused(f"order {order_id} not found for this customer")
    return TOOLS[tool](order)
