"""HTTP API.

* ``POST /tickets`` resolves a ticket.
* ``GET /escalations`` lists the open queue; ``POST /escalations/{id}/resolve`` closes one.
* ``GET /healthz`` (liveness) and ``GET /readyz`` (database reachable) need no token.

Every other route needs ``Authorization: Bearer <SUPPORT_API_TOKEN>`` and is rate limited per
client address, in the shared database so the limit holds across replicas. Failed sign-ins are
throttled per address. ``GET /escalations`` pages with ``limit`` (max 500) and ``offset``.
Posting a ticket id that was already resolved returns the stored resolution; the same id with a
different customer email gets 409.

(No ``from __future__ import annotations``: FastAPI resolves the route dependencies at runtime.)
"""

import os
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from teamcore import RateLimiter, SQLRateLimiter, configure, ping, secret
from teamcore.web import AuthThrottle, api_caller, health_router, rate_limit, service_app

from .escalations import TicketConflict
from .models import Resolution, Ticket
from .pipeline import SupportDesk
from .settings import Settings, build_desk


class ResolveBody(BaseModel):
    by: str = Field(min_length=1, max_length=200)


def create_app(
    desk: SupportDesk,
    api_token: str | None,
    limiter: RateLimiter,
    *,
    throttle: AuthThrottle | None = None,
) -> FastAPI:
    app = service_app("support-desk", "0.3.0", closing=[desk, desk.escalations.engine])
    app.include_router(health_router({"database": lambda: ping(desk.escalations.engine)}))

    caller = api_caller(api_token, throttle)
    guard = [Depends(rate_limit(limiter))]

    @app.post("/tickets", dependencies=guard)
    async def resolve(ticket: Ticket, _: Annotated[str, Depends(caller)]) -> Resolution:
        try:
            return await desk.handle(ticket)
        except TicketConflict as exc:
            raise HTTPException(409, "ticket id was already used for another customer") from exc

    # Plain functions: FastAPI runs them in its thread pool, off the event loop.
    @app.get("/escalations", dependencies=guard)
    def queue(
        _: Annotated[str, Depends(caller)],
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> list[dict[str, Any]]:
        return desk.escalations.open(limit, offset)

    @app.post("/escalations/{escalation_id}/resolve", dependencies=guard)
    def close(
        escalation_id: int, body: ResolveBody, _: Annotated[str, Depends(caller)]
    ) -> dict[str, Any]:
        if not desk.escalations.resolve(escalation_id, body.by):
            raise HTTPException(404, "no open escalation with that id")
        return {"id": escalation_id, "status": "resolved"}

    return app


def app_from_env() -> FastAPI:
    """Uvicorn factory: each worker process builds its own desk, pools and telemetry."""
    settings = Settings.from_env()
    configure("support-desk")
    token = secret("SUPPORT_API_TOKEN")
    if not token and os.environ.get("SUPPORT_INSECURE_NO_AUTH") != "1":
        raise RuntimeError("SUPPORT_API_TOKEN is not set")
    desk = build_desk(settings)
    engine = desk.escalations.engine
    limiter = SQLRateLimiter(engine, limit=settings.rate_limit, window=60)
    # Failed sign-ins: 10 per address per 5 minutes, counted across every replica.
    throttle = AuthThrottle(SQLRateLimiter(engine, limit=10, window=300))
    return create_app(desk, token, limiter, throttle=throttle)
