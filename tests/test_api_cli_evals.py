import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from support_desk import cli
from support_desk.actions import JSONOrderSystem
from support_desk.api import create_app
from support_desk.escalations import EscalationQueue
from support_desk.evaluation import THRESHOLDS, evaluate
from support_desk.knowledge import KnowledgeBase
from support_desk.pipeline import SupportDesk
from support_desk.settings import Settings, build_desk
from teamcore import MemoryRateLimiter, ScriptedLLM

TRIAGE = {"topic": "other", "urgency": "low", "route": "escalate", "reason": "r"}
SUMMARY = {"summary": "s", "customer_ask": "a", "facts": [], "suggested_next_step": "n"}
TICKET = {"id": "t9", "customer_email": "sam@example.com", "subject": "s", "body": "hello"}


def desk(kb: KnowledgeBase, orders: JSONOrderSystem, queue: EscalationQueue) -> SupportDesk:
    return SupportDesk(
        ScriptedLLM({"triage": [TRIAGE], "escalation": [SUMMARY]}), kb, orders, queue
    )


def test_api_requires_token(
    kb: KnowledgeBase, orders: JSONOrderSystem, queue: EscalationQueue
) -> None:
    client = TestClient(create_app(desk(kb, orders, queue), "secret", MemoryRateLimiter(rate=100)))
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.post("/tickets", json=TICKET).status_code == 401
    assert client.get("/escalations", headers={"Authorization": "Bearer nope"}).status_code == 401
    auth = {"Authorization": "Bearer secret"}
    resolved = client.post("/tickets", json=TICKET, headers=auth).json()
    assert resolved["route"] == "escalate"
    assert client.get("/escalations", headers=auth).json()[0]["ticket_id"] == "t9"
    assert (
        client.post("/tickets", json={**TICKET, "customer_email": "nope"}, headers=auth).status_code
        == 422
    )
    reused = client.post(
        "/tickets", json={**TICKET, "customer_email": "x@example.com"}, headers=auth
    )
    assert reused.status_code == 409
    escalation_id = resolved["escalation_id"]
    closed = client.post(f"/escalations/{escalation_id}/resolve", json={"by": "sam"}, headers=auth)
    assert closed.json() == {"id": escalation_id, "status": "resolved"}
    again = client.post(f"/escalations/{escalation_id}/resolve", json={"by": "sam"}, headers=auth)
    assert again.status_code == 404
    assert client.get("/readyz").json()["ready"] is True


def test_api_without_token(
    kb: KnowledgeBase, orders: JSONOrderSystem, queue: EscalationQueue
) -> None:
    client = TestClient(create_app(desk(kb, orders, queue), None, MemoryRateLimiter(rate=100)))
    assert client.get("/escalations").status_code == 200


async def test_offline_evals_pass_thresholds() -> None:
    report = await evaluate()
    assert report.failures(THRESHOLDS) == [], report.render()
    assert len(report.results) >= 10


def test_cli_eval(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["eval"]) == 0
    assert "route_accuracy" in capsys.readouterr().out


def test_settings_and_cli_ask_queue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kb: KnowledgeBase,
    orders: JSONOrderSystem,
) -> None:
    monkeypatch.setenv("DATABASE_URL", str(tmp_path / "s.db"))
    monkeypatch.setenv("TRACE_FILE", str(tmp_path / "t.jsonl"))
    settings = Settings.from_env()
    assert settings.database_url.endswith("s.db")
    real = build_desk(settings)
    real.escalations.engine.dispose()
    assert Settings.from_env({"TRACE_FILE": ""}).trace_file is None
    queue = EscalationQueue(tmp_path / "s.db")
    monkeypatch.setattr(cli, "build_desk", lambda s: desk(kb, orders, queue))
    assert cli.main(["ask", "--email", "sam@example.com", "hello"]) == 0
    assert json.loads(capsys.readouterr().out)["route"] == "escalate"
    assert cli.main(["queue"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["customer_email"] == "sam@example.com"
    monkeypatch.delenv("SUPPORT_API_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        cli.main(["serve"])
    queue.close()


def test_api_rate_limit(kb: KnowledgeBase, orders: JSONOrderSystem, queue: EscalationQueue) -> None:
    client = TestClient(create_app(desk(kb, orders, queue), "secret", MemoryRateLimiter(rate=1)))
    auth = {"Authorization": "Bearer secret"}
    assert client.get("/escalations", headers=auth).status_code == 200
    limited = client.get("/escalations", headers=auth)
    assert limited.status_code == 429 and "retry-after" in limited.headers


def test_cli_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[object] = []

    class FakeStore:
        def __init__(self, engine: object, embedder: object) -> None:
            calls.append(embedder)

        async def sync(self, passages: list[object]) -> dict[str, int]:
            return {"embedded": len(passages), "removed": 0, "total": len(passages)}

    monkeypatch.setenv("DATABASE_URL", str(tmp_path / "i.db"))
    monkeypatch.setattr(cli, "VectorStore", FakeStore)
    assert cli.main(["index"]) == 0
    assert json.loads(capsys.readouterr().out)["embedded"] > 0 and calls


def test_cli_serve(monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn

    started: dict[str, object] = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: started.update(kw, app=app))
    monkeypatch.delenv("SUPPORT_API_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        cli.main(["serve"])
    monkeypatch.setenv("SUPPORT_API_TOKEN", "x" * 20)
    assert cli.main(["serve", "--port", "9999", "--workers", "2"]) == 0
    assert started["app"] == "support_desk.api:app_from_env" and started["factory"] is True
    assert started["workers"] == 2
    assert cli.main(["serve", "--insecure-no-auth"]) == 0


def test_app_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from support_desk.api import app_from_env

    monkeypatch.setenv("DATABASE_URL", str(tmp_path / "f.db"))
    monkeypatch.delenv("SUPPORT_API_TOKEN", raising=False)
    monkeypatch.delenv("SUPPORT_INSECURE_NO_AUTH", raising=False)
    with pytest.raises(RuntimeError):
        app_from_env()
    monkeypatch.setenv("SUPPORT_API_TOKEN", "y" * 20)
    client = TestClient(app_from_env())
    assert client.get("/readyz").json()["ready"] is True
    assert client.get("/escalations").status_code == 401


def test_queue_pages_and_auth_throttle(
    kb: KnowledgeBase, orders: JSONOrderSystem, queue: EscalationQueue
) -> None:
    from support_desk.models import Escalation, Ticket, Triage

    for i in range(3):
        queue.add(
            Ticket(id=f"p{i}", customer_email="a@example.com", subject="s", body="b"),
            Triage.model_validate(TRIAGE),
            "r",
            Escalation.model_validate(SUMMARY),
        )
    app = create_app(desk(kb, orders, queue), "secret", MemoryRateLimiter(rate=100))
    with TestClient(app) as client:
        auth = {"Authorization": "Bearer secret"}
        page = client.get("/escalations?limit=2&offset=1", headers=auth).json()
        assert [e["ticket_id"] for e in page] == ["p1", "p2"]
        assert client.get("/escalations?limit=501", headers=auth).status_code == 422
        for _ in range(10):
            client.get("/escalations", headers={"Authorization": "Bearer guess"})
        assert client.get("/escalations", headers=auth).status_code == 429
