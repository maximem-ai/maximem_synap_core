"""KU retirement is deferred until the document's own vectors are on disk.

Issue #16: the detection block used to call execute_supersessions the moment
the classifier returned SUPERSEDE — before the replacement memory's vector
persist had run. A vector-upsert outage in the persist gather then produced
permanent data loss: the old fact was already retired (gone from retrieval)
and the replacement never got a vector, so the fact vanished outright.

Now the retirement is queued in the detection block and executed only after
the persist gather, and only when the vector leg succeeded. On a vector
failure the old memories keep serving and the next successful ingest of the
same content re-detects and retires them then.
"""
import os

# This repository is Synap Core: the manager, Stage 4 and the start-up check
# load Core's prompt pack and hooks only when the edition says so.
os.environ.setdefault("SYNAP_EDITION", "core")

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from synap.cloud.agents.ingestion.models import (
    ExtractedMemory,
    MemoryDestination,
    MemoryType,
    Scope,
)
from synap.cloud.agents.ingestion.models.pipeline import Stage3Output
from synap.cloud.agents.ingestion.pipeline import stage4_organization
from synap.cloud.agents.ingestion.pipeline.stage4_organization import Stage4Organizer

pytestmark = pytest.mark.asyncio


def _scope() -> Scope:
    return Scope(
        client_id=uuid4(), instance_id=uuid4(),
        customer_id=uuid4(), user_id=uuid4(),
    )


def _mem(content: str) -> ExtractedMemory:
    return ExtractedMemory(
        memory_id=uuid4(),
        memory_type=MemoryType.FACTS,
        content=content,
        confidence=0.9,
        destination=MemoryDestination.MEMORIES,
        source_document_id="doc-x",
        entities_mentioned=[],
    )


def _ku_result(supersessions):
    return SimpleNamespace(
        supersessions=supersessions,
        skips=[],
        enrichments=[],
        defers=[],
        deletions=[],
        retraction_sweeps=[],
        subject_candidates=[],
    )


def _organizer(monkeypatch, supersessions, vector_exc=None, supersede_exc=None):
    """A Stage 4 organizer with every persistence leg mocked out.

    Returns (organizer, storage, order) where ``order`` records the sequence
    of vector-persist completion vs. supersession execution.
    """
    monkeypatch.setattr(stage4_organization, "start_span", lambda *a, **k: nullcontext())
    monkeypatch.setattr(
        stage4_organization, "set_current_span_attributes", lambda *a, **k: None
    )
    monkeypatch.setattr(
        stage4_organization.anchor_resolver, "enabled_for", lambda *a, **k: False
    )

    order = []

    storage = MagicMock()
    storage._embedding = MagicMock()
    storage._embedding.embed_batch = AsyncMock(return_value=[[0.1] * 4])
    storage.persist_rdbms = AsyncMock(return_value=SimpleNamespace(
        memory_ids=[uuid4()], candidate_ids=[], entity_ids=[], knowledge_ids=[],
    ))
    storage.execute_skips = AsyncMock(return_value=0)
    storage.execute_enrichments = AsyncMock(return_value=0)
    storage.suppress_retired_value_echoes = AsyncMock(return_value=[])
    storage.execute_supersessions = AsyncMock(
        side_effect=supersede_exc if supersede_exc else lambda **kw: order.append("superseded") or 1
    )

    detector = MagicMock()
    detector.detect_updates = AsyncMock(return_value=_ku_result(supersessions))

    organizer = Stage4Organizer.__new__(Stage4Organizer)
    organizer._config = MagicMock()
    organizer._storage = storage
    organizer._entity_resolver = None
    organizer._session_factory = None
    organizer._knowledge_update_detector = detector
    organizer._hqe_generator = None

    async def _graph_ok(**kw):
        return SimpleNamespace(entity_ids=[], relationship_ids=[])

    async def _vector_ok(**kw):
        order.append("vector")
        return SimpleNamespace(vector_ids=[str(uuid4())])

    async def _vector_down(**kw):
        order.append("vector")
        raise vector_exc or Exception("vector store down")

    def _empty(**fields):
        async def _leg(**kw):
            return SimpleNamespace(**fields)
        return _leg

    organizer._persist_graph_safe = AsyncMock(side_effect=_graph_ok)
    organizer._persist_vector_safe = AsyncMock(
        side_effect=_vector_down if vector_exc else _vector_ok
    )
    organizer._persist_entity_vectors_safe = AsyncMock(
        side_effect=_empty(entity_vector_ids=[])
    )
    organizer._persist_triple_vectors_safe = AsyncMock(
        side_effect=_empty(triple_vector_ids=[])
    )
    organizer._persist_chunk_vectors_safe = AsyncMock(
        side_effect=_empty(chunk_vector_ids=[], chunk_count=0)
    )
    organizer._persist_question_vectors_safe = AsyncMock(
        side_effect=_empty(question_vector_ids=[], question_count=0)
    )
    organizer._release_graph_after_write = AsyncMock()
    return organizer, storage, order


async def test_vector_failure_keeps_old_memories_serving(monkeypatch):
    """The vector leg failed: the queued retirement must never run."""
    actions = [object()]
    organizer, storage, order = _organizer(monkeypatch, actions, vector_exc=Exception("boom"))

    output = await organizer.organize_and_persist(
        stage3_output=Stage3Output(input_id="x", memories=[_mem("new fact")], entities=[], relationships=[]),
        scope=_scope(), document_id="doc-x", content=None,
    )

    storage.execute_supersessions.assert_not_awaited()
    assert output.partial_failure is True
    assert any("supersession deferred" in d for d in output.failure_details)


async def test_vector_success_retires_after_persist(monkeypatch):
    """The vector leg succeeded: retirement runs, and only after the persist."""
    actions = [object()]
    organizer, storage, order = _organizer(monkeypatch, actions)

    output = await organizer.organize_and_persist(
        stage3_output=Stage3Output(input_id="x", memories=[_mem("new fact")], entities=[], relationships=[]),
        scope=_scope(), document_id="doc-x", content=None,
    )

    storage.execute_supersessions.assert_awaited_once()
    assert storage.execute_supersessions.await_args.kwargs["actions"] is actions
    assert order == ["vector", "superseded"]
    assert output.partial_failure is False


async def test_supersession_failure_is_non_fatal(monkeypatch):
    """A failing retirement must not fail the persist: the old memories keep
    serving and the failure is recorded, same as every other KU leg."""
    organizer, storage, order = _organizer(
        monkeypatch, [object()], supersede_exc=Exception("retire down")
    )

    output = await organizer.organize_and_persist(
        stage3_output=Stage3Output(input_id="x", memories=[_mem("new fact")], entities=[], relationships=[]),
        scope=_scope(), document_id="doc-x", content=None,
    )

    storage.execute_supersessions.assert_awaited_once()
    assert output.partial_failure is True
    assert any("knowledge_update supersession" in d for d in output.failure_details)
    # The vector leg itself succeeded — its ids are still reported.
    assert output.vector_ids


async def test_no_detection_no_retirement(monkeypatch):
    """Without a detector (or with no memories) nothing is queued or executed."""
    actions = [object()]
    organizer, storage, order = _organizer(monkeypatch, actions)
    organizer._knowledge_update_detector = None

    output = await organizer.organize_and_persist(
        stage3_output=Stage3Output(input_id="x", memories=[_mem("new fact")], entities=[], relationships=[]),
        scope=_scope(), document_id="doc-x", content=None,
    )

    storage.execute_supersessions.assert_not_awaited()
    assert order == ["vector"]
    assert output.partial_failure is False
