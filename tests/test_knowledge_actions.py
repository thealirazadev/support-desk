from pathlib import Path

import pytest

from support_desk.actions import ActionRefused, JSONOrderSystem, run_action
from support_desk.knowledge import KnowledgeBase, split_markdown, tokens


def test_split_markdown_by_heading() -> None:
    passages = split_markdown("faq.md", "intro text\n# One\nfirst\n## Two\nsecond\n# Empty\n")
    assert [(p.id, p.title, p.text) for p in passages] == [
        ("faq#1", "Faq", "intro text"),
        ("faq#2", "One", "first"),
        ("faq#3", "Two", "second"),
    ]


def test_tokens_drop_stopwords() -> None:
    assert tokens("How do I reset MY password?") == ["reset", "password"]


async def test_search_ranks_relevant_section_first(kb: KnowledgeBase) -> None:
    hits = await kb.search("how long does international shipping to the UK take")
    assert hits[0].passage.id == "shipping#2"
    assert (await kb.search("password reset link"))[0].passage.id == "account#1"
    assert await kb.search("zebra quantum") == []
    assert kb.rank("return policy", 2)
    assert kb.get("returns#1") is not None and kb.get("nope") is None


def test_empty_dir_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        KnowledgeBase.from_dir(tmp_path)


async def test_actions_check_ownership(orders: JSONOrderSystem) -> None:
    facts = await run_action(orders, "get_tracking", " a1001 ", "Maya@Example.com")
    assert facts["tracking_number"] == "1Z999AA10123456784"
    assert (await run_action(orders, "get_order_status", "A1002", "maya@example.com"))[
        "status"
    ] == "processing"
    with pytest.raises(ActionRefused, match="not found"):
        await run_action(orders, "get_order_status", "B2001", "maya@example.com")
    with pytest.raises(ActionRefused, match="not found"):
        await run_action(orders, "get_order_status", "Z9", "maya@example.com")
    with pytest.raises(ActionRefused, match="not allowed"):
        await run_action(orders, "issue_refund", "A1001", "maya@example.com")
