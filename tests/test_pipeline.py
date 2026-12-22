import pytest

from support_desk.actions import JSONOrderSystem
from support_desk.escalations import EscalationQueue
from support_desk.knowledge import KnowledgeBase
from support_desk.models import Route, Ticket
from support_desk.pipeline import HOLDING_REPLY, SupportDesk, unsafe_reply
from teamcore import LLMError, MemoryExporter, ScriptedLLM, Tracer

SUMMARY = {"summary": "s", "customer_ask": "a", "facts": [], "suggested_next_step": "n"}


def triage(route: str, **extra: object) -> dict[str, object]:
    return {"topic": "shipping", "urgency": "normal", "route": route, "reason": "r", **extra}


def ticket(body: str, email: str = "maya@example.com") -> Ticket:
    return Ticket(id="t1", customer_email=email, subject="s", body=body)


@pytest.fixture
def make(kb: KnowledgeBase, orders: JSONOrderSystem, queue: EscalationQueue):
    def build(script: dict[str, list[object]]) -> tuple[SupportDesk, ScriptedLLM, MemoryExporter]:
        llm = ScriptedLLM(script)
        spans = MemoryExporter()
        return SupportDesk(llm, kb, orders, queue, tracer=Tracer(spans)), llm, spans

    return build


async def test_grounded_answer(make) -> None:
    desk, llm, spans = make(
        {
            "triage": [triage("knowledge")],
            "knowledge": [
                {"answer": "3 to 5 days.", "citations": ["shipping#1"], "answerable": True}
            ],
        }
    )
    result = await desk.handle(ticket("How long is standard shipping?"))
    assert result.route is Route.KNOWLEDGE and result.citations == ["shipping#1"]
    prompt = llm.calls_for("knowledge")[0][1]["content"]
    assert '<passage id="shipping#1"' in prompt
    assert {"ticket", "retrieve", "agent.triage", "agent.knowledge"} <= set(spans.names())
    assert result.trace_id == spans.spans[-1].trace_id


@pytest.mark.parametrize(
    "answer",
    [
        {"answer": "x", "citations": [], "answerable": True},
        {"answer": "x", "citations": ["account#9"], "answerable": True},
        {"answer": "x", "citations": ["shipping#1"], "answerable": False},
        {
            "answer": "We will issue you a full refund.",
            "citations": ["shipping#1"],
            "answerable": True,
        },
        {"answer": "Ask omar@example.com", "citations": ["shipping#1"], "answerable": True},
        {"answer": "   ", "citations": ["shipping#1"], "answerable": True},
    ],
)
async def test_unsafe_answers_escalate(make, queue: EscalationQueue, answer: dict) -> None:
    desk, _, _ = make(
        {"triage": [triage("knowledge")], "knowledge": [answer], "escalation": [SUMMARY]}
    )
    result = await desk.handle(ticket("How long is standard shipping?"))
    assert result.route is Route.ESCALATE and result.reply == HOLDING_REPLY
    assert queue.open()[0]["reason"] == result.escalation_reason


async def test_no_retrieval_match_skips_model(make) -> None:
    desk, llm, _ = make({"triage": [triage("knowledge")], "escalation": [SUMMARY]})
    result = await desk.handle(ticket("Do you sponsor marathon runners?"))
    assert result.escalation_reason == "no help-center page matches the question"
    assert llm.calls_for("knowledge") == []


@pytest.mark.parametrize(
    "body",
    [
        "I want a refund for A1001",
        "I'll contact my lawyer",
        "cancel my order now",
        "Were my two orders refunded yet?",
        "I want refunds for both",
        "I disputed the charge with my bank",
        "I've filed two chargebacks",
        "My lawyers will hear about this",
        "I'm suing you",
        "There are unauthorized charges on my card",
        "This is a fraudulent charge",
        "Please cancel order A1001",
        "I cancelled my order yesterday, where is my money?",
    ],
)
async def test_policy_forces_escalation(make, body: str) -> None:
    desk, llm, _ = make({"triage": [triage("knowledge")], "escalation": [SUMMARY]})
    result = await desk.handle(ticket(body))
    assert result.route is Route.ESCALATE and result.escalation_reason.startswith("policy")
    assert llm.calls_for("knowledge") == []


async def test_urgent_escalates(make) -> None:
    desk, _, _ = make(
        {"triage": [{**triage("knowledge"), "urgency": "urgent"}], "escalation": [SUMMARY]}
    )
    assert (await desk.handle(ticket("help"))).escalation_reason == "policy: urgent ticket"


async def test_action_happy_path(make) -> None:
    desk, llm, _ = make(
        {
            "triage": [triage("action", order_id="A1001")],
            "action": [{"tool": "get_tracking", "order_id": "a1001"}],
            "action_reply": [{"reply": "It shipped with UPS."}],
        }
    )
    result = await desk.handle(ticket("Where is A1001?"))
    assert result.route is Route.ACTION and result.reply == "It shipped with UPS."
    assert "1Z999AA10123456784" in llm.calls_for("action_reply")[0][1]["content"]


async def test_action_asks_for_order_number(make) -> None:
    desk, llm, _ = make({"triage": [triage("action")]})
    result = await desk.handle(ticket("where is my stuff"))
    assert "order number" in result.reply and llm.calls_for("action") == []


@pytest.mark.parametrize(
    "plan",
    [
        {"tool": "get_tracking", "order_id": "B2001"},  # different from what triage saw
        {"tool": "delete_order", "order_id": "A1001"},  # not allowlisted
    ],
)
async def test_action_refusals_escalate(make, plan: dict) -> None:
    desk, _, _ = make(
        {"triage": [triage("action", order_id="A1001")], "action": [plan], "escalation": [SUMMARY]}
    )
    assert (await desk.handle(ticket("Where is A1001?"))).route is Route.ESCALATE


async def test_other_customers_order_escalates(make) -> None:
    desk, llm, _ = make(
        {
            "triage": [triage("action", order_id="B2001")],
            "action": [{"tool": "get_order_status", "order_id": "B2001"}],
            "escalation": [SUMMARY],
        }
    )
    result = await desk.handle(ticket("status of B2001?"))
    assert result.escalation_reason == "order B2001 not found for this customer"
    assert llm.calls_for("action_reply") == []


async def test_triage_failure_escalates_with_fallback_summary(make, queue: EscalationQueue) -> None:
    desk, _, _ = make({"triage": [LLMError("down")], "escalation": [LLMError("down")]})
    result = await desk.handle(ticket("hello"))
    assert result.route is Route.ESCALATE and "triage failed" in result.escalation_reason
    assert queue.open()[0]["summary"]["customer_ask"].startswith("(summary unavailable")


async def test_agent_failure_mid_route_escalates(make) -> None:
    desk, _, _ = make(
        {"triage": [triage("knowledge")], "knowledge": ["junk", "junk"], "escalation": [SUMMARY]}
    )
    result = await desk.handle(ticket("How long is standard shipping?"))
    assert result.escalation_reason.startswith("agent failed")


async def test_escalate_route_and_idempotent_queue(make, queue: EscalationQueue) -> None:
    desk, _, _ = make({"triage": [triage("escalate")] * 2, "escalation": [SUMMARY] * 2})
    first = await desk.handle(ticket("my item is wrong colour"))
    second = await desk.handle(ticket("my item is wrong colour"))
    assert first.escalation_id == second.escalation_id and len(queue.open()) == 1


def test_unsafe_reply_rules() -> None:
    assert unsafe_reply("We'll refund you today", "a@b.co")
    assert unsafe_reply("I can give you a partial credit", "a@b.co")
    for promise in (
        "We\u2019ll refund you today",
        "We've issued you a full refund.",
        "I'm processing a refund now",
        "We are sending a credit to your account",
        "You'll receive a full refund within 5 days.",
        "We have refunded your order.",
        "Your refund has been processed.",
        "A full refund will be issued to your card.",
        "Your credit is on its way.",
        "Your refund\u2019s been approved.",
    ):
        assert unsafe_reply(promise, "a@b.co"), promise
    assert unsafe_reply("Our returns page explains refunds.", "a@b.co") is None
    assert unsafe_reply("We can't refund orders here; a person will reply.", "a@b.co") is None
    assert unsafe_reply("Return shipping is free for US orders.", "a@b.co") is None
    assert unsafe_reply("Refunds are processed within 5 days of the return.", "a@b.co") is None
    assert unsafe_reply("We emailed a@b.co", "A@B.co") is None


async def test_resubmitted_ticket_is_replayed_without_model_calls(make) -> None:
    desk, llm, _ = make(
        {
            "triage": [triage("knowledge")],
            "knowledge": [
                {"answer": "3 to 5 days.", "citations": ["shipping#1"], "answerable": True}
            ],
        }
    )
    first = await desk.handle(ticket("How long is standard shipping?"))
    again = await desk.handle(ticket("How long is standard shipping?", "MAYA@example.com"))
    assert again == first and len(llm.calls) == 2


async def test_reused_ticket_id_never_returns_another_customers_reply(make) -> None:
    from support_desk.escalations import TicketConflict

    desk, llm, _ = make({"triage": [triage("action", order_id="A1001")]})
    llm.script["action"] = [{"tool": "get_tracking", "order_id": "A1001"}]
    llm.script["action_reply"] = [{"reply": "A1001 is with the carrier, tracking 1Z999."}]
    await desk.handle(ticket("Where is A1001?"))
    with pytest.raises(TicketConflict):
        await desk.handle(ticket("Where is A1001?", "omar@example.com"))
    assert len(llm.calls) == 3


async def test_search_outage_escalates(make, queue: EscalationQueue) -> None:
    from teamcore import IntegrationError

    class Down:
        async def search(self, query: str, k: int = 4) -> list[object]:
            raise IntegrationError("embeddings", "gave up after 4 attempts")

    desk, _, _ = make({"triage": [triage("knowledge")], "escalation": [SUMMARY]})
    desk.knowledge = Down()
    result = await desk.handle(ticket("How long is standard shipping?"))
    assert result.route is Route.ESCALATE
    assert result.escalation_reason.startswith("service unavailable: embeddings")


def test_resolution_record_keeps_the_first(queue: EscalationQueue) -> None:
    from support_desk.escalations import TicketConflict, resolutions
    from support_desk.models import Resolution, Topic, Urgency

    def made(reply: str) -> Resolution:
        return Resolution(
            ticket_id="r1",
            route=Route.KNOWLEDGE,
            topic=Topic.SHIPPING,
            urgency=Urgency.NORMAL,
            reply=reply,
            trace_id="t",
        )

    assert queue.record(made("first"), "a@b.co").reply == "first"
    assert queue.record(made("second"), "A@B.co").reply == "first"
    assert queue.resolution("r1") == made("first") and queue.resolution("none") is None
    with pytest.raises(TicketConflict):
        queue.record(made("third"), "c@d.co")
    with queue.engine.begin() as conn:  # a row stored before owners were recorded
        conn.execute(
            resolutions.insert().values(
                ticket_id="old", resolution=made("x").model_dump_json(), created_at="t"
            )
        )
    assert queue.resolution("old", "c@d.co") == made("x")


async def test_aclose_closes_clients(make) -> None:
    desk, _, _ = make({})
    await desk.aclose()
