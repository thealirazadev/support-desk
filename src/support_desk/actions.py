"""Read-only actions the action agent may ask for, and the checks around them.

The model only picks a tool name and an order id. Code decides whether the tool is on the
allowlist and whether the order belongs to the customer who wrote in; it never sees another
customer's order. Refunds, cancellations and address changes are not tools at all: they go to a
person.

Order systems: ``ShopifyOrderSystem`` reads orders from the Shopify Admin GraphQL API with a
read-only token (``read_orders`` scope). ``JSONOrderSystem`` reads a file, for demos and tests.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx

from teamcore import IntegrationError
from teamcore import http as team_http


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
    async def get_order(self, order_id: str) -> Order | None: ...


def normalise_order_id(order_id: str) -> str:
    return order_id.strip().lstrip("#").upper()


class JSONOrderSystem:
    """Orders from a JSON file; stands in for the order API in demos and tests."""

    def __init__(self, path: str | Path) -> None:
        raw: list[dict[str, Any]] = json.loads(Path(path).read_text(encoding="utf-8"))
        self._orders = {normalise_order_id(o["id"]): Order(**o) for o in raw}

    async def get_order(self, order_id: str) -> Order | None:
        return self._orders.get(normalise_order_id(order_id))


ORDER_QUERY = """
query OrderByName($query: String!) {
  orders(first: 5, query: $query) {
    nodes {
      name
      email
      displayFulfillmentStatus
      cancelledAt
      totalPriceSet { shopMoney { amount currencyCode } }
      lineItems(first: 25) { nodes { name quantity } }
      fulfillments(first: 5) {
        estimatedDeliveryAt
        trackingInfo(first: 1) { company number }
      }
    }
  }
}
"""


class ShopifyOrderSystem:
    """Orders from Shopify's Admin GraphQL API.

    Uses a custom-app access token with only the ``read_orders`` scope, so this integration
    cannot change anything in the store even if every other check failed. Throttled queries
    (Shopify's cost-based rate limit) are retried after the wait Shopify reports.
    """

    def __init__(
        self,
        shop: str,
        token: str,
        *,
        api_version: str = "2025-10",
        client: httpx.AsyncClient | None = None,
        max_throttle_retries: int = 3,
    ) -> None:
        shop = shop.strip().removeprefix("https://").removesuffix("/")
        if not shop.endswith(".myshopify.com"):
            shop = f"{shop}.myshopify.com"
        self.url = f"https://{shop}/admin/api/{api_version}/graphql.json"
        self._client = client or httpx.AsyncClient(timeout=20)
        self._owns_client = client is None
        self._headers = {"X-Shopify-Access-Token": token, "Content-Type": "application/json"}
        self.max_throttle_retries = max_throttle_retries

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _query(self, variables: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(self.max_throttle_retries + 1):
            response = await team_http.request(
                self._client,
                "POST",
                self.url,
                service="shopify",
                idempotent=True,  # a read-only query
                json={"query": ORDER_QUERY, "variables": variables},
                headers=self._headers,
            )
            body: dict[str, Any] = response.json()
            errors = body.get("errors") or []
            throttled = any((e.get("extensions") or {}).get("code") == "THROTTLED" for e in errors)
            if throttled:
                if attempt == self.max_throttle_retries:
                    raise IntegrationError("shopify", "still throttled after retries")
                cost = (body.get("extensions") or {}).get("cost") or {}
                status = cost.get("throttleStatus") or {}
                restore = float(status.get("restoreRate") or 50)
                await asyncio.sleep(min(10.0, 100 / restore))
                continue
            if errors:
                raise IntegrationError("shopify", "; ".join(str(e.get("message")) for e in errors))
            return body.get("data") or {}
        raise AssertionError("unreachable")  # pragma: no cover

    async def get_order(self, order_id: str) -> Order | None:
        wanted = normalise_order_id(order_id)
        if not wanted.isalnum() or len(wanted) > 32:
            return None  # never pass free text into Shopify's search syntax
        data = await self._query({"query": f"name:{wanted}"})
        for node in ((data.get("orders") or {}).get("nodes")) or []:
            if normalise_order_id(node.get("name") or "") == wanted:
                return self._order(node)
        return None

    @staticmethod
    def _order(node: dict[str, Any]) -> Order:
        fulfillments = node.get("fulfillments") or []
        tracking: dict[str, Any] = next(
            (t for f in fulfillments for t in (f.get("trackingInfo") or [])), {}
        )
        delivery = next(
            (f.get("estimatedDeliveryAt") for f in fulfillments if f.get("estimatedDeliveryAt")),
            None,
        )
        status = (
            "cancelled"
            if node.get("cancelledAt")
            else str(node.get("displayFulfillmentStatus") or "unknown").lower()
        )
        money = ((node.get("totalPriceSet") or {}).get("shopMoney")) or {}
        items = [
            f"{i.get('name')} x{i.get('quantity')}"
            for i in ((node.get("lineItems") or {}).get("nodes") or [])
        ]
        return Order(
            id=normalise_order_id(node.get("name") or ""),
            customer_email=node.get("email") or "",
            status=status,
            items=items,
            total=float(money.get("amount") or 0),
            carrier=tracking.get("company"),
            tracking_number=tracking.get("number"),
            estimated_delivery=(delivery or "")[:10] or None,
        )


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


async def run_action(
    orders: OrderSystem, tool: str, order_id: str, customer_email: str
) -> dict[str, Any]:
    if tool not in TOOLS:
        raise ActionRefused(f"tool {tool!r} is not allowed")
    order = await orders.get_order(order_id)
    # Same message whether the order is missing or someone else's, so the reply leaks nothing.
    if (
        order is None
        or not order.customer_email
        or (order.customer_email.lower() != customer_email.lower())
    ):
        raise ActionRefused(f"order {order_id} not found for this customer")
    return TOOLS[tool](order)
