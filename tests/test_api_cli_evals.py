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
from teamcore import ScriptedLLM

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
    client = TestClient(create_app(desk(kb, orders, queue), "secret"))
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


def test_api_without_token(
    kb: KnowledgeBase, orders: JSONOrderSystem, queue: EscalationQueue
) -> None:
    client = TestClient(create_app(desk(kb, orders, queue), None))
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
    monkeypatch.setenv("SUPPORT_DB", str(tmp_path / "s.db"))
    monkeypatch.setenv("TRACE_FILE", str(tmp_path / "t.jsonl"))
    settings = Settings.from_env()
    assert settings.db == tmp_path / "s.db"
    real = build_desk(settings)
    real.escalations.close()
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
