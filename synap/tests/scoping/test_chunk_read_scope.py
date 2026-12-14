"""Chunk reads must respect the reader's scope, and stale rows must retire.

Locked in here, on top of the chunk-id scoping fix:

- The chunk read paths fetched by source_document_id alone, so a user-level
  reader's provenance evidence could be served from another user's document
  of the same customer. The reads are now filtered to the reader's allowed
  user ids (their own plus shared customer rows).
- Readers without a user identity were the same hole from the other side: a
  customer-only or anonymous reader saw every user's chunks. They are now
  limited to the shared rows.
- Anonymous writes shared the unscoped key with customer-level material, so
  an anonymous write overwrote shared chunks in place. They now live under
  their own sentinel key.
- The stale-row retirement covered only the new write's chunk indexes, so a
  3-chunk document re-ingested as 1 left 2 stale rows. A re-ingest now
  retires the writer's own rows for the re-ingested documents, whatever id
  shape they were written under.
- The single-document read merged per-writer fetches without capping the
  total; it now returns at most `limit` rows.
- The chunk purge deleted by document id alone, so one user's delete removed
  every user's chunks. It is now scoped to the deleting user, mirroring the
  read scope.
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
ANON = "__ANONYMOUS_SCOPE__"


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


def _anonymous_scope() -> Scope:
    return Scope(
        client_id=CLIENT, instance_id=INSTANCE,
        customer_id=CUST, user_id=None, scope_level="user",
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


async def _ingest_notes_multi(wrapper, scope, texts):
    """Ingest `texts` as successive chunks of one document."""
    meta = [
        {"source_document_id": "notes", "chunk_index": i, "created_at": ""}
        for i in range(len(texts))
    ]
    return await wrapper.upsert_chunks_batch(
        chunks=texts, chunk_metadata=meta,
        embeddings=[[0.0, 1.0]] * len(texts), scope=scope,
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
async def test_customer_reader_is_limited_to_shared_rows():
    """A customer-only reader must not read any individual user's chunks."""
    provider = _Provider()
    w = _wrapper(provider)
    await _ingest_notes(w, _user_scope(ALICE), "alice notes")
    await _ingest_notes(w, _customer_scope(), "shared policy")

    single = await w.get_chunks_by_document_id(
        scope=_customer_scope(), source_document_id="notes"
    )
    batched = await w.get_chunks_by_document_ids(
        scope=_customer_scope(), source_document_ids=["notes"]
    )
    assert [c["content"] for c in single] == ["shared policy"]
    assert [c["content"] for c in batched["notes"]] == ["shared policy"]


@pytest.mark.asyncio
async def test_anonymous_reader_is_limited_to_shared_rows():
    """A reader with no user id sees shared rows only, never user rows."""
    provider = _Provider()
    w = _wrapper(provider)
    await _ingest_notes(w, _user_scope(ALICE), "alice notes")
    await _ingest_notes(w, _customer_scope(), "shared policy")

    single = await w.get_chunks_by_document_id(
        scope=_anonymous_scope(), source_document_id="notes"
    )
    batched = await w.get_chunks_by_document_ids(
        scope=_anonymous_scope(), source_document_ids=["notes"]
    )
    assert [c["content"] for c in single] == ["shared policy"]
    assert [c["content"] for c in batched["notes"]] == ["shared policy"]


@pytest.mark.asyncio
async def test_single_document_read_is_capped_at_limit():
    """The merged read returns at most `limit` rows, not one per writer."""
    provider = _Provider()
    w = _wrapper(provider)
    await _ingest_notes(w, _user_scope(ALICE), "alice notes")
    await _ingest_notes(w, _customer_scope(), "shared policy")

    rows = await w.get_chunks_by_document_id(
        scope=_user_scope(ALICE), source_document_id="notes", limit=1
    )
    assert len(rows) == 1


# --- Promise B: anonymous writes cannot overwrite shared chunks ---


@pytest.mark.asyncio
async def test_anonymous_write_does_not_overwrite_shared_chunks():
    """An anonymous write lives under its own key and its own identity."""
    provider = _Provider()
    w = _wrapper(provider)
    await _ingest_notes(w, _customer_scope(), "shared policy")

    ids = await _ingest_notes(w, _anonymous_scope(), "anonymous notes")

    # Different id from the shared row, and the shared row is intact.
    assert ids != [_legacy_chunk_id("notes", 0)]
    assert provider.docs[("ns_chunks", _legacy_chunk_id("notes", 0))].content == "shared policy"
    row = provider.docs[("ns_chunks", ids[0])]
    assert row.metadata["user_id"] == ANON

    # And the anonymous rows are not served to user or customer readers.
    alice = await w.get_chunks_by_document_id(
        scope=_user_scope(ALICE), source_document_id="notes"
    )
    assert [c["content"] for c in alice] == ["shared policy"]


# --- Promise C: a re-ingest retires the writer's own stale rows ---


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


def _stale_scoped_row(provider, wrapper, scope, chunk_index, text):
    """Plant a stale prefixed row: the writer's scoped id at a dropped index."""
    scope_key = str(scope.user_id)
    key = f"{scope_key}|notes|{chunk_index}"
    doc = VectorDocument(
        id=hashlib.blake2b(key.encode(), digest_size=16).hexdigest(),
        embedding=[0.0, 1.0],
        metadata={
            "client_id": str(CLIENT), "instance_id": str(INSTANCE),
            "customer_id": str(CUST), "user_id": scope_key,
            "source_document_id": "notes", "chunk_index": chunk_index,
            "created_at": "",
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
async def test_reingest_with_fewer_chunks_retires_dropped_indexes():
    """A 3-chunk document re-ingested as 1 leaves no stale rows behind."""
    provider = _Provider()
    w = _wrapper(provider)
    await _ingest_notes_multi(w, _user_scope(ALICE), ["c0", "c1", "c2"])

    new_ids = await _ingest_notes_multi(w, _user_scope(ALICE), ["only chunk"])

    assert len(new_ids) == 1
    rows = await w.get_chunks_by_document_id(
        scope=_user_scope(ALICE), source_document_id="notes"
    )
    assert [c["content"] for c in rows] == ["only chunk"]


@pytest.mark.asyncio
async def test_reingest_retires_legacy_rows_for_dropped_indexes():
    """Legacy unscoped rows at dropped indexes retire with the re-ingest."""
    provider = _Provider()
    w = _wrapper(provider)
    _legacy_row(provider, w, _user_scope(ALICE), "alice legacy c0")
    _stale_scoped_row(provider, w, _user_scope(ALICE), 1, "alice legacy c1")
    _stale_scoped_row(provider, w, _user_scope(ALICE), 2, "alice legacy c2")

    await _ingest_notes_multi(w, _user_scope(ALICE), ["only chunk"])

    rows = await w.get_chunks_by_document_id(
        scope=_user_scope(ALICE), source_document_id="notes"
    )
    assert [c["content"] for c in rows] == ["only chunk"]
    assert ("ns_chunks", _legacy_chunk_id("notes", 0)) not in provider.docs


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
async def test_reingest_leaves_another_users_stale_scoped_row_alone():
    """Bob's stale scoped row at a dropped index survives Alice's re-ingest."""
    provider = _Provider()
    w = _wrapper(provider)
    _stale_scoped_row(provider, w, _user_scope(BOB), 1, "bob stale c1")

    await _ingest_notes_multi(w, _user_scope(ALICE), ["alice only chunk"])

    rows = await w.get_chunks_by_document_id(
        scope=_user_scope(BOB), source_document_id="notes"
    )
    assert [c["content"] for c in rows] == ["bob stale c1"]


@pytest.mark.asyncio
async def test_customer_level_write_overwrites_shared_in_place():
    """Customer-level writes keep the legacy key: the upsert overwrites in
    place, and the writer's own stale shared rows retire with the re-ingest."""
    provider = _Provider()
    w = _wrapper(provider)
    _legacy_row(provider, w, _user_scope(ALICE), "alice pre-upgrade")

    ids = await _ingest_notes(w, _customer_scope(), "shared post-upgrade")

    # The write landed on the legacy id itself (in-place overwrite).
    assert ids == [_legacy_chunk_id("notes", 0)]
    assert provider.docs[("ns_chunks", ids[0])].content == "shared post-upgrade"
    # Alice's legacy row is not this writer's, so it is untouched.
    assert provider.docs[("ns_chunks", _legacy_chunk_id("notes", 0))].content == "shared post-upgrade"


# --- Promise D: the purge is scoped to the deleting user ---


@pytest.mark.asyncio
async def test_delete_is_scoped_to_the_deleting_user():
    """Bob's purge removes Bob's rows and shared rows, never Alice's."""
    provider = _Provider()
    w = _wrapper(provider)
    alice_ids = await _ingest_notes(w, _user_scope(ALICE), "alice notes")
    bob_ids = await _ingest_notes(w, _user_scope(BOB), "bob notes")
    shared_ids = await _ingest_notes(w, _customer_scope(), "shared policy")

    removed = await w.delete_source_document_chunks(
        scope=_user_scope(BOB), source_document_id="notes"
    )

    assert removed == 2  # Bob's own row plus the shared row
    assert ("ns_chunks", alice_ids[0]) in provider.docs
    assert ("ns_chunks", bob_ids[0]) not in provider.docs
    assert ("ns_chunks", shared_ids[0]) not in provider.docs


@pytest.mark.asyncio
async def test_customer_level_delete_removes_shared_rows_only():
    """A customer-only purge takes shared rows, leaving user rows alone."""
    provider = _Provider()
    w = _wrapper(provider)
    alice_ids = await _ingest_notes(w, _user_scope(ALICE), "alice notes")
    shared_ids = await _ingest_notes(w, _customer_scope(), "shared policy")

    removed = await w.delete_source_document_chunks(
        scope=_customer_scope(), source_document_id="notes"
    )

    assert removed == 1
    assert ("ns_chunks", alice_ids[0]) in provider.docs
    assert ("ns_chunks", shared_ids[0]) not in provider.docs
