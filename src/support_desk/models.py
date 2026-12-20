"""Shapes passed between the agents and the code around them."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, EmailStr, Field


class Topic(StrEnum):
    ORDER_STATUS = "order_status"
    SHIPPING = "shipping"
    RETURNS_REFUNDS = "returns_refunds"
    BILLING = "billing"
    ACCOUNT = "account"
    PRODUCT = "product"
    OTHER = "other"


class Urgency(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


class Route(StrEnum):
    KNOWLEDGE = "knowledge"
    ACTION = "action"
    ESCALATE = "escalate"


class Ticket(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    customer_email: EmailStr
    subject: str = Field(max_length=300)
    body: str = Field(min_length=1, max_length=8000)


class Triage(BaseModel):
    topic: Topic
    urgency: Urgency
    route: Route
    order_id: str | None = Field(None, description="Order number if the customer gave one")
    reason: str = Field(description="One sentence on why this route")


class GroundedAnswer(BaseModel):
    answer: str = Field(description="Reply to the customer, using only the passages")
    citations: list[str] = Field(description="Ids of the passages the answer relies on")
    answerable: bool = Field(description="False when the passages do not answer the question")


class ActionPlan(BaseModel):
    tool: str = Field(description="One of the allowed tools")
    order_id: str


class ActionReply(BaseModel):
    reply: str


class Escalation(BaseModel):
    summary: str = Field(description="What happened, in two or three sentences")
    customer_ask: str = Field(description="What the customer wants")
    facts: list[str] = Field(default_factory=list, description="Order ids, dates, amounts given")
    suggested_next_step: str


class Resolution(BaseModel):
    ticket_id: str
    route: Route
    topic: Topic
    urgency: Urgency
    reply: str
    citations: list[str] = Field(default_factory=list)
    escalation_id: int | None = None
    escalation_reason: str | None = None
    trace_id: str
