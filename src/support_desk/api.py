"""HTTP API: ``POST /tickets`` resolves a ticket; ``GET /escalations`` is the human queue.

Every route but ``/healthz`` needs ``Authorization: Bearer <token>``: the queue holds customer
emails, and the ticket endpoint spends model tokens.
"""

from __future__ import annotations

import hmac
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException

from .models import Resolution, Ticket
from .pipeline import SupportDesk


def create_app(desk: SupportDesk, api_token: str | None) -> FastAPI:
    app = FastAPI(title="support-desk", version="0.1.0")

    async def authorize(authorization: Annotated[str | None, Header()] = None) -> None:
        if api_token is None:
            return
        scheme, _, token = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(
            token.encode(), api_token.encode()
        ):
            raise HTTPException(401, "missing or invalid bearer token")

    auth = [Depends(authorize)]

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/tickets", dependencies=auth)
    async def resolve(ticket: Ticket) -> Resolution:
        return await desk.handle(ticket)

    @app.get("/escalations", dependencies=auth)
    async def escalations() -> list[dict[str, Any]]:
        return desk.escalations.open()

    return app
