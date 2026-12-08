"""Chunk reads must respect the reader's scope, and legacy rows must retire.

Two follow-ups to the chunk-id scoping fix, both locked in here:

- The chunk read paths fetched by source_document_id alone, so a user-level
  reader's provenance evidence could be served from another user's document
  of the same customer. The reads are now filtered to the reader's allowed
  user ids (their own plus shared customer rows).
- The scoped-id change orphaned pre-upgrade rows: a re-ingest wrote the new
  prefixed id while the writer's old unscoped row kept serving next to it.
  A user-level write now retires the writer's own legacy row for the same
  key, and never touches another writer's legacy row.
"""
from __future__ import annotations

import hashlib
import uuid as _uuid

import pytest

from synap.cloud.agents.ingestion.models.inputs import Scope
from synap.cloud.agents.ingestion.storage.vector_wrapper import AsyncVectorWrapper
from synap.providers.vector.models import VectorDocument

CLIENT = _uuid.uuid5(_uuid.NAMESPACE_URL, "cli_test")
INSTANCE = _uuid.uuid5(_uuid.NAMESPACE_URL, "inst_test")
CUST = _uuid.uuid5(CLIENT, "infosys")
ALICE = _uuid.uuid5(CUST, "alice")
BOB = _uuid.uuid5(CUST, "bob")
SENTINEL = "__CUSTOMER_SCOPE__"


def _user_scope(user_id) -> Scope:
    return Scope(
        client_id=CLIENT, instance_id=INSTANCE,
        customer_id=CUST, user_id=user_id, scope_level="user",
    )


def _customer_scope() -> Scope:
    return Scope(
        client_id=CLIENT, instance_id=INSTANCE,
        customer_id=CUST, user_id=None, scope_level="customer",
    )


def _legacy_chunk_id(source_doc_id: str, chunk_index: int) -> str:
    key = f"{source_doc_id}|{chunk_index}"
    return hashlib.blake2b(key.encode(), digest_size=16).hexdigest()


class _Provider:
    """In-memory surface for the chunk paths: upsert, filtered get_all, get, delete."""

    def __init__(self):
        self.docs = {}

    def upsert(self, namespace, documents):
        for d in documents:
            self.docs[(namespace, d.id)] = d

    def get_all(self, namespace, filters=None, limit=500):
        rows = [d for (ns, _), d in self.docs.items() if ns == namespace]
        if filters:
            for key, value in filters.items():
                if isinstance(value, dict) and "$in" in value:
                    rows = [d for d in rows if d.metadata.get(key) in value["$in"]]
                else:
                    rows = [d for d in rows if d.metadata.get(key) == value]
        return rows[:limit]

    def get(self, namespace, ids):
        return [self.docs[(namespace, i)] for i in ids if (namespace, i) in self.docs]

    def delete(self, namespace, ids):
        removed = 0
        for i in ids:
            if (namespace, i) in self.docs:
                del self.docs[(namespace, i)]
                removed += 1
        return removed


def _wrapper(provider):
    w = AsyncVectorWrapper.__new__(AsyncVectorWrapper)
    w._provider = provider
    w._get_chunks_namespace = lambda scope: "ns_chunks"
    return w


async def _ingest_notes(wrapper, scope, text):
    meta = [{"source_document_id": "notes", "chunk_index": 0, "created_at": ""}]
    return await wrapper.upsert_chunks_batch(
        chunks=[text], chunk_metadata=meta,
        embeddings=[[0.0, 1.0]], scope=scope,
    )


# --- Promise A: the read paths apply the reader's allowed scope ---


@pytest.mark.asyncio
async def test_user_reader_cannot_read_another_users_chunks():
    """Read-after-write across users: Alice's provenance chunk must not serve
    Bob's source_evidence fetch, in either read shape."""
    provider = _Provider()
    w = _wrapper(provider)
    await _ingest_notes(w, _user_scope(ALICE), "alice notes")

    single = await w.get_chunks_by_document_id(
        scope=_user_scope(BOB), source_document_id="notes"
    )
    batched = await w.get_chunks_by_document_ids(
        scope=_user_scope(BOB), source_document_ids=["notes"]
    )
    assert single == []
    assert batched == {"notes": []}

    alice_single = await w.get_chunks_by_document_id(
        scope=_user_scope(ALICE), source_document_id="notes"
    )
    alice_batched = await w.get_chunks_by_document_ids(
        scope=_user_scope(ALICE), source_document_ids=["notes"]
    )
    assert [c["content"] for c in alice_single] == ["alice notes"]
    assert [c["content"] for c in alice_batched["notes"]] == ["alice notes"]


@pytest.mark.asyncio
async def test_user_reader_sees_shared_customer_chunks():
    """Shared (customer-level) material stays readable next to user rows."""
    provider = _Provider()
    w = _wrapper(provider)
    await _ingest_notes(w, _customer_scope(), "shared policy")

    rows = await w.get_chunks_by_document_id(
        scope=_user_scope(ALICE), source_document_id="notes"
    )
    assert [c["content"] for c in rows] == ["shared policy"]


@pytest.mark.asyncio
async def test_customer_reader_still_sees_user_rows():
    """A customer-level reader sees the whole collection, as before."""
    provider = _Provider()
    w = _wrapper(provider)
    await _ingest_notes(w, _user_scope(ALICE), "alice notes")

    rows = await w.get_chunks_by_document_id(
        scope=_customer_scope(), source_document_id="notes"
    )
    assert [c["content"] for c in rows] == ["alice notes"]


# --- Promise B: a re-ingest retires the writer's own legacy row ---


def _legacy_row(provider, wrapper, scope, text):
    """Plant a pre-upgrade row: legacy unscoped id, writer's user_id metadata."""
    doc = VectorDocument(
        id=_legacy_chunk_id("notes", 0),
        embedding=[0.0, 1.0],
        metadata={
            "client_id": str(CLIENT), "instance_id": str(INSTANCE),
            "customer_id": str(CUST), "user_id": str(scope.user_id),
            "source_document_id": "notes", "chunk_index": 0, "created_at": "",
        },
        content=text,
    )
    provider.upsert("ns_chunks", [doc])


@pytest.mark.asyncio
async def test_reingest_retires_the_writers_own_legacy_row():
    provider = _Provider()
    w = _wrapper(provider)
    _legacy_row(provider, w, _user_scope(ALICE), "alice pre-upgrade")

    new_ids = await _ingest_notes(w, _user_scope(ALICE), "alice post-upgrade")

    legacy_id = _legacy_chunk_id("notes", 0)
    assert ("ns_chunks", legacy_id) not in provider.docs
    assert ("ns_chunks", new_ids[0]) in provider.docs
    assert provider.docs[("ns_chunks", new_ids[0])].content == "alice post-upgrade"

    rows = await w.get_chunks_by_document_id(
        scope=_user_scope(ALICE), source_document_id="notes"
    )
    assert [c["content"] for c in rows] == ["alice post-upgrade"]


@pytest.mark.asyncio
async def test_reingest_leaves_another_users_legacy_row_alone():
    """Bob's legacy row belongs to Bob; Alice's re-ingest must not touch it."""
    provider = _Provider()
    w = _wrapper(provider)
    _legacy_row(provider, w, _user_scope(BOB), "bob pre-upgrade")

    await _ingest_notes(w, _user_scope(ALICE), "alice post-upgrade")

    legacy_id = _legacy_chunk_id("notes", 0)
    assert provider.docs[("ns_chunks", legacy_id)].content == "bob pre-upgrade"


@pytest.mark.asyncio
async def test_customer_level_write_does_not_retire_legacy_rows():
    """Customer-level writes keep the legacy key: the upsert overwrote in
    place, so a delete pass would only risk deleting the fresh row."""
    provider = _Provider()
    w = _wrapper(provider)
    _legacy_row(provider, w, _user_scope(ALICE), "alice pre-upgrade")

    ids = await _ingest_notes(w, _customer_scope(), "shared post-upgrade")

    # The write landed on the legacy id itself (in-place overwrite).
    assert ids == [_legacy_chunk_id("notes", 0)]
    assert provider.docs[("ns_chunks", ids[0])].content == "shared post-upgrade"
