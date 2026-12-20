from collections.abc import Iterator
from pathlib import Path

import pytest

from support_desk.actions import JSONOrderSystem
from support_desk.escalations import EscalationQueue
from support_desk.knowledge import KnowledgeBase
from support_desk.settings import DATA


@pytest.fixture(scope="session")
def kb() -> KnowledgeBase:
    return KnowledgeBase.from_dir(DATA / "help-center")


@pytest.fixture(scope="session")
def orders() -> JSONOrderSystem:
    return JSONOrderSystem(DATA / "orders.json")


@pytest.fixture
def queue(tmp_path: Path) -> Iterator[EscalationQueue]:
    q = EscalationQueue(tmp_path / "q.db")
    yield q
    q.close()


@pytest.fixture
def queue_sqlite() -> Iterator[EscalationQueue]:
    q = EscalationQueue()
    yield q
    q.close()
