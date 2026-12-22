"""The desk's migrations build exactly the tables the code defines, on SQLite and Postgres."""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine, text

from support_desk.cli import main
from support_desk.escalations import EscalationQueue
from support_desk.schema import DESK, HISTORIES
from teamcore import make_engine, schema

POSTGRES = os.environ.get("TEST_DATABASE_URL", "")


@pytest.fixture(params=["sqlite", "postgres"])
def engine(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Engine]:
    if request.param == "postgres":
        if not POSTGRES:
            pytest.skip("TEST_DATABASE_URL not set")
        built = make_engine(POSTGRES)
        with built.begin() as conn:
            conn.execute(text("DROP SCHEMA public CASCADE"))
            conn.execute(text("CREATE SCHEMA public"))
    else:
        built = make_engine(str(tmp_path / "desk.db"))
    yield built
    built.dispose()


def test_migrations_match_the_tables(engine: Engine) -> None:
    for history in HISTORIES:
        schema.upgrade(engine, history)
        assert schema.differences(engine, history) == []
    schema.downgrade(engine, DESK, "base")
    schema.upgrade(engine, DESK)
    assert schema.differences(engine, DESK) == []


def test_a_database_made_by_create_all_is_taken_over(engine: Engine) -> None:
    for metadata in DESK.metadata():
        metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO resolutions (ticket_id, resolution, created_at) "
                "VALUES ('t1', '{}', 'now')"
            )
        )
    EscalationQueue(engine)
    assert schema.is_current(engine, DESK)
    assert schema.differences(engine, DESK) == []
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM resolutions")).scalar() == 1


def test_db_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DATABASE_URL", str(tmp_path / "cli.db"))
    assert main(["db", "check"]) == 1
    assert main(["db", "upgrade"]) == 0
    assert main(["db", "check"]) == 0
    out = capsys.readouterr().out
    assert "teamcore: teamcore_0001 (current)" in out
    assert "support_desk: support_desk_0001 (current)" in out
