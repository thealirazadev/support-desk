"""HTTP API.

* ``POST /tickets`` resolves a ticket.
* ``GET /escalations`` lists the open queue; ``POST /escalations/{id}/resolve`` closes one.
* ``GET /healthz`` (liveness) and ``GET /readyz`` (database reachable) need no token.

Every other route needs ``Authorization: Bearer <SUPPORT_API_TOKEN>`` and is rate limited per
credential, in the shared database so the limit holds across replicas.

(No ``from __future__ import annotations``: FastAPI resolves the route dependencies at runtime.)
"""

import os
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from teamcore import RateLimiter, SQLRateLimiter, configure, ping, secret
from teamcore.web import bearer_auth, client_key, harden, health_router, rate_limit, single_token

from .models import Resolution, Ticket
from .pipeline import SupportDesk
from .settings import Settings, build_desk


class ResolveBody(BaseModel):
    by: str = Field(min_length=1, max_length=200)


async def _local() -> str:
    return "local"


def create_app(desk: SupportDesk, api_token: str | None, limiter: RateLimiter) -> FastAPI:
    app = FastAPI(title="support-desk", version="0.2.0")
    harden(app)
    app.include_router(health_router({"database": lambda: ping(desk.escalations.engine)}))

    caller = bearer_auth(single_token(api_token)) if api_token else _local
    guard = [Depends(rate_limit(limiter, client_key))]

    @app.post("/tickets", dependencies=guard)
    async def resolve(ticket: Ticket, _: Annotated[str, Depends(caller)]) -> Resolution:
        return await desk.handle(ticket)

    @app.get("/escalations", dependencies=guard)
    async def queue(_: Annotated[str, Depends(caller)]) -> list[dict[str, Any]]:
        return desk.escalations.open()

    @app.post("/escalations/{escalation_id}/resolve", dependencies=guard)
    async def close(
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
    limiter = SQLRateLimiter(desk.escalations.engine, limit=settings.rate_limit, window=60)
    return create_app(desk, token, limiter)
