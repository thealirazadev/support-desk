import json
import os
from collections.abc import Iterator

import httpx
import pytest
import respx
from sqlalchemy import Engine, text

from support_desk.actions import ActionRefused, ShopifyOrderSystem, run_action
from support_desk.escalations import EscalationQueue
from support_desk.knowledge import KnowledgeBase, load_passages
from support_desk.models import Escalation, Route, Ticket, Topic, Triage, Urgency
from support_desk.settings import DATA, Settings, build_orders, build_retriever
from support_desk.vectors import HashingEmbedder, HybridKnowledgeBase, OpenAIEmbeddings, VectorStore
from teamcore import IntegrationError, LLMSettings, make_engine

SHOP = "https://demo.myshopify.com/admin/api/2025-10/graphql.json"
POSTGRES = os.environ.get("TEST_DATABASE_URL", "")


def order_node(**over: object) -> dict[str, object]:
    node: dict[str, object] = {
        "name": "#1001",
        "email": "maya@example.com",
        "displayFulfillmentStatus": "FULFILLED",
        "cancelledAt": None,
        "totalPriceSet": {"shopMoney": {"amount": "58.00", "currencyCode": "USD"}},
        "lineItems": {"nodes": [{"name": "Linen shirt", "quantity": 1}]},
        "fulfillments": [
            {
                "estimatedDeliveryAt": "2026-12-23T00:00:00Z",
                "trackingInfo": [{"company": "UPS", "number": "1Z999"}],
            }
        ],
    }
    node.update(over)
    return node


def gql(*nodes: dict[str, object]) -> httpx.Response:
    return httpx.Response(200, json={"data": {"orders": {"nodes": list(nodes)}}})


@respx.mock
async def test_shopify_order_lookup() -> None:
    route = respx.post(SHOP).mock(return_value=gql(order_node(name="#10011"), order_node()))
    shop = ShopifyOrderSystem("demo", "shpat_x")
    order = await shop.get_order("#1001")
    assert order is not None and order.id == "1001" and order.status == "fulfilled"
    assert (order.carrier, order.tracking_number, order.estimated_delivery) == (
        "UPS",
        "1Z999",
        "2026-12-23",
    )
    assert order.items == ["Linen shirt x1"] and order.total == 58.0
    request = route.calls[0].request
    assert request.headers["x-shopify-access-token"] == "shpat_x"
    assert json.loads(request.content)["variables"] == {"query": "name:1001"}
    facts = await run_action(shop, "get_tracking", "1001", "MAYA@example.com")
    assert facts["tracking_number"] == "1Z999"
    await shop.aclose()


@respx.mock
async def test_shopify_refuses_free_text_and_handles_missing() -> None:
    route = respx.post(SHOP).mock(return_value=gql())
    shop = ShopifyOrderSystem("https://demo.myshopify.com/", "t")
    assert await shop.get_order("1001 OR email:*") is None
    assert route.call_count == 0
    assert await shop.get_order("1001") is None
    respx.post(SHOP).mock(return_value=gql(order_node(cancelledAt="2026-12-01", email=None)))
    cancelled = await shop.get_order("1001")
    assert cancelled is not None and cancelled.status == "cancelled"
    with pytest.raises(ActionRefused):  # an order with no email belongs to nobody
        await run_action(shop, "get_order_status", "1001", "maya@example.com")


@respx.mock
async def test_shopify_throttling_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    import support_desk.actions as actions

    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(actions.asyncio, "sleep", no_sleep)
    throttled = httpx.Response(
        200,
        json={
            "errors": [{"message": "Throttled", "extensions": {"code": "THROTTLED"}}],
            "extensions": {"cost": {"throttleStatus": {"restoreRate": 50}}},
        },
    )
    respx.post(SHOP).mock(side_effect=[throttled, gql(order_node())])
    assert await ShopifyOrderSystem("demo", "t").get_order("1001") is not None
    respx.post(SHOP).mock(return_value=throttled)
    with pytest.raises(IntegrationError, match="throttled"):
        await ShopifyOrderSystem("demo", "t", max_throttle_retries=1).get_order("1001")
    respx.post(SHOP).mock(
        return_value=httpx.Response(200, json={"errors": [{"message": "bad field"}]})
    )
    with pytest.raises(IntegrationError, match="bad field"):
        await ShopifyOrderSystem("demo", "t").get_order("1001")
    respx.post(SHOP).mock(return_value=httpx.Response(401, text="Invalid API key"))
    with pytest.raises(IntegrationError, match="401"):
        await ShopifyOrderSystem("demo", "t").get_order("1001")


def test_build_orders(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="SHOPIFY_SHOP"):
        build_orders(Settings(orders="shopify"))
    monkeypatch.setenv("SHOPIFY_ACCESS_TOKEN", "t")
    shop = build_orders(Settings.from_env({"SUPPORT_ORDERS": "shopify", "SHOPIFY_SHOP": "demo"}))
    assert isinstance(shop, ShopifyOrderSystem) and "demo.myshopify.com" in shop.url


async def test_hashing_embedder() -> None:
    embedder = HashingEmbedder(64)
    a, b, c = await embedder.embed(["return policy days", "return policy days", "zebra"])
    assert a == b and a != c and abs(sum(v * v for v in a) - 1) < 1e-9


@respx.mock
async def test_openai_embeddings_batches_and_validates() -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["model"] == "emb" and body["dimensions"] == 3
        data = [{"index": i, "embedding": [0.1, 0.2, 0.3]} for i in range(len(body["input"]))]
        return httpx.Response(200, json={"data": list(reversed(data))})

    route = respx.post("https://llm.test/v1/embeddings").mock(side_effect=reply)
    embedder = OpenAIEmbeddings("emb", 3, base_url="https://llm.test/v1", api_key="k", batch_size=2)
    assert len(await embedder.embed(["a", "b", "c"])) == 3 and route.call_count == 2
    respx.post("https://llm.test/v1/embeddings").mock(
        return_value=httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})
    )
    with pytest.raises(IntegrationError, match="wrong size"):
        await embedder.embed(["a"])
    respx.post("https://llm.test/v1/embeddings").mock(
        return_value=httpx.Response(200, json={"data": []})
    )
    with pytest.raises(IntegrationError, match="asked for 1"):
        await embedder.embed(["a"])


@pytest.fixture
def pg() -> Iterator[Engine]:
    if not POSTGRES:
        pytest.skip("TEST_DATABASE_URL not set")
    engine = make_engine(POSTGRES)
    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE"))
        conn.execute(text("CREATE SCHEMA public"))
    yield engine
    engine.dispose()


async def test_vector_store_sync_and_hybrid_search(pg: Engine) -> None:
    passages = load_passages(DATA / "help-center")
    store = VectorStore(pg, HashingEmbedder(128))
    assert await store.sync(passages) == {
        "embedded": len(passages),
        "removed": 0,
        "total": len(passages),
    }
    assert (await store.sync(passages))["embedded"] == 0
    assert (await store.sync(passages[1:]))["removed"] == 1
    await store.sync(passages)
    nearest = await store.nearest("international shipping to the UK", 3)
    assert nearest[0][0] == "shipping#2" and nearest[0][1] > 0.2
    hybrid = HybridKnowledgeBase(KnowledgeBase(passages), store, min_similarity=0.35)
    hits = await hybrid.search("How long does international shipping to the UK take?")
    assert hits[0].passage.id == "shipping#2"
    assert await hybrid.search("zebra quantum") == []


async def test_vector_store_rebuilds_when_the_dimension_changes(pg: Engine) -> None:
    passages = load_passages(DATA / "help-center")
    await VectorStore(pg, HashingEmbedder(128)).sync(passages)
    resized = VectorStore(pg, HashingEmbedder(64))
    assert await resized.nearest("shipping", 3) == []  # the old vectors are gone, not an error
    assert (await resized.sync(passages))["embedded"] == len(passages)
    assert (await resized.nearest("international shipping to the UK", 1))[0][0] == "shipping#2"
    assert (await VectorStore(pg, HashingEmbedder(64)).sync(passages))["embedded"] == 0


def test_vector_stores_starting_together_do_not_collide(pg: Engine) -> None:
    import threading

    pg.dispose()
    engine = make_engine(POSTGRES, pool_size=8)
    start, errors = threading.Barrier(8), []

    def open_store() -> None:
        start.wait()
        try:
            VectorStore(engine, HashingEmbedder(8))
        except Exception as exc:
            errors.append(exc)

    with engine.begin() as conn:
        conn.execute(text("DROP EXTENSION IF EXISTS vector CASCADE"))
    threads = [threading.Thread(target=open_store) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    engine.dispose()
    assert errors == []


def test_vector_store_needs_postgres() -> None:
    with pytest.raises(ValueError, match="Postgres"):
        VectorStore(make_engine("sqlite://"), HashingEmbedder(8))


async def test_build_retriever_hybrid(pg: Engine) -> None:
    retriever = build_retriever(
        Settings(retrieval="hybrid", embeddings_dimensions=8), pg, LLMSettings(api_key="k")
    )  # type: ignore[arg-type]
    assert isinstance(retriever, HybridKnowledgeBase)
    await retriever.aclose()  # closes the embeddings client it owns


@pytest.fixture(params=["sqlite", "postgres"])
def queue(request: pytest.FixtureRequest) -> Iterator[EscalationQueue]:
    if request.param == "postgres":
        if not POSTGRES:
            pytest.skip("TEST_DATABASE_URL not set")
        engine = make_engine(POSTGRES)
        with engine.begin() as conn:
            conn.execute(text("DROP TABLE IF EXISTS escalations"))
        q = EscalationQueue(engine)
        yield q
        engine.dispose()
    else:
        q = EscalationQueue()
        yield q
        q.close()


def test_escalation_queue(queue: EscalationQueue) -> None:
    summary = Escalation(summary="s", customer_ask="a", suggested_next_step="n")

    def add(ticket_id: str, urgency: Urgency) -> int:
        ticket = Ticket(id=ticket_id, customer_email="a@b.co", subject="s", body="b")
        triage = Triage(topic=Topic.BILLING, urgency=urgency, route=Route.ESCALATE, reason="r")
        return queue.add(ticket, triage, "policy", summary)

    low = add("t1", Urgency.LOW)
    urgent = add("t2", Urgency.URGENT)
    assert add("t1", Urgency.LOW) == low
    assert [e["id"] for e in queue.open()] == [urgent, low]
    assert queue.resolve(urgent, "sam") and not queue.resolve(urgent, "sam")
    assert [e["id"] for e in queue.open()] == [low]


def test_queue_handles_a_concurrent_insert(monkeypatch: pytest.MonkeyPatch) -> None:
    queue = EscalationQueue()
    summary = Escalation(summary="s", customer_ask="a", suggested_next_step="n")
    ticket = Ticket(id="t1", customer_email="a@b.co", subject="s", body="b")
    triage = Triage(topic=Topic.BILLING, urgency=Urgency.LOW, route=Route.ESCALATE, reason="r")
    first = queue.add(ticket, triage, "policy", summary)
    real_find = queue._find
    calls = iter([None])  # the pre-check misses, as if another worker inserted in between
    monkeypatch.setattr(queue, "_find", lambda tid: next(calls, real_find(tid)))
    assert queue.add(ticket, triage, "policy", summary) == first
    queue.close()


@respx.mock
async def test_order_system_outage_escalates(
    kb: KnowledgeBase, queue_sqlite: EscalationQueue
) -> None:
    from support_desk.pipeline import SupportDesk
    from teamcore import ScriptedLLM

    respx.post(SHOP).mock(return_value=httpx.Response(503))
    llm = ScriptedLLM(
        {
            "triage": [
                {
                    "topic": "order_status",
                    "urgency": "normal",
                    "route": "action",
                    "order_id": "1001",
                    "reason": "r",
                }
            ],
            "action": [{"tool": "get_tracking", "order_id": "1001"}],
            "escalation": [
                {"summary": "s", "customer_ask": "a", "facts": [], "suggested_next_step": "n"}
            ],
        }
    )
    shop = ShopifyOrderSystem("demo", "t")
    shop._client = httpx.AsyncClient()
    import teamcore.http as team_http

    async def fast(*args: object, **kwargs: object) -> httpx.Response:
        kwargs["backoff"] = 0
        return await original(*args, **kwargs)  # type: ignore[arg-type]

    original = team_http.request
    desk = SupportDesk(llm, kb, shop, queue_sqlite)
    import support_desk.actions as actions

    actions.team_http.request = fast  # type: ignore[assignment]
    try:
        result = await desk.handle(
            Ticket(id="x", customer_email="maya@example.com", subject="s", body="Where is 1001?")
        )
    finally:
        actions.team_http.request = original  # type: ignore[assignment]
    assert result.route is Route.ESCALATE and "service unavailable" in result.escalation_reason
