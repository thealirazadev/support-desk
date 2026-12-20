"""A small load test in CI: concurrent tickets through the real app, with a fixed model reply.

It catches regressions such as blocking calls on the event loop, lock contention in the stores,
or a rate limiter that throttles below its configured limit. The numbers are generous bounds for a
shared CI runner, not a benchmark; ``load/locustfile.py`` is for real load runs.
"""

import asyncio
import statistics
import time
from pathlib import Path

import httpx

from support_desk.actions import JSONOrderSystem
from support_desk.api import create_app
from support_desk.escalations import EscalationQueue
from support_desk.knowledge import KnowledgeBase
from support_desk.pipeline import SupportDesk
from support_desk.settings import DATA
from teamcore import FixedLLM, SQLRateLimiter, Tracer

REPLIES = {
    "triage": {"topic": "shipping", "urgency": "low", "route": "knowledge", "reason": "policy"},
    "knowledge": {
        "answer": "Standard shipping takes 3 to 5 business days.",
        "citations": ["shipping#1"],
        "answerable": True,
    },
}


async def test_concurrent_tickets(tmp_path: Path) -> None:
    queue = EscalationQueue(tmp_path / "load.db")
    desk = SupportDesk(
        FixedLLM(REPLIES, delay=0.01),
        KnowledgeBase.from_dir(DATA / "help-center"),
        JSONOrderSystem(DATA / "orders.json"),
        queue,
        tracer=Tracer(otel=False),
    )
    limiter = SQLRateLimiter(queue.engine, limit=10_000, window=60)
    app = create_app(desk, "load-test-token", limiter)
    transport = httpx.ASGITransport(app=app)
    latencies: list[float] = []
    async with httpx.AsyncClient(transport=transport, base_url="http://desk") as client:
        semaphore = asyncio.Semaphore(20)

        async def one(n: int) -> int:
            async with semaphore:
                started = time.perf_counter()
                response = await client.post(
                    "/tickets",
                    headers={"Authorization": "Bearer load-test-token"},
                    json={
                        "id": f"t{n}",
                        "customer_email": "sam@example.com",
                        "subject": "Shipping",
                        "body": "How long does standard shipping take?",
                    },
                )
                latencies.append(time.perf_counter() - started)
                return response.status_code

        statuses = await asyncio.gather(*(one(n) for n in range(300)))
    queue.close()
    assert set(statuses) == {200}
    p95 = statistics.quantiles(latencies, n=20)[-1]
    assert p95 < 2.0, f"p95 {p95:.3f}s"
