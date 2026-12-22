"""The desk's migration history (see teamcore.schema). ``HISTORIES`` is everything
``support-desk db`` manages: the core's tables, then the desk's.

``kb_passages`` is not migrated: it is a rebuildable index whose vector size follows
``EMBEDDINGS_DIMENSIONS``, so the vector store creates it (``support-desk index`` refills it).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from sqlalchemy import MetaData

from teamcore.schema import CORE, Migrations


def _metadata() -> Sequence[MetaData]:
    from . import escalations

    return (escalations.metadata,)


DESK = Migrations("support_desk", Path(__file__).resolve().parent / "migrations", _metadata)
HISTORIES = (CORE, DESK)
