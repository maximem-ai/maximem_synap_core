"""Chunk vector ids must not collide across users of one customer.

The chunks collection is shared per customer and chunk ids are derived from
caller-supplied document ids. Two users who both ingest a document called
"notes" used to overwrite each other's chunks: the second upsert replaced the
first user's chunk text and user_id, so the first user's provenance then served
the other user's text. These tests lock the scoped-id behaviour in.
"""
from __future__ import annotations

import uuid as _uuid

import pytest

from synap.cloud.agents.ingestion.models.inputs import Scope
from synap.cloud.agents.ingestion.storage.vector_wrapper import (
    AsyncVectorWrapper,
    _chunk_scope_key,
)

CLIENT = _uuid.uuid5(_uuid.NAMESPACE_URL, "cli_test")
INSTANCE = _uuid.uuid5(_uuid.NAMESPACE_URL, "inst_test")
CUST = _uuid.uuid5(CLIENT, "infosys")
ALICE = _uuid.uuid5(CUST, "alice")
BOB = _uuid.uuid5(CUST, "bob")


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


class _Doc:
    def __init__(self, id_, content, meta):
        self.id = id_
        self.content = content
        self.metadata = meta


class _Provider:
    """Minimal in-memory upsert surface, enough for the chunk path."""

    def __init__(self):
        self.docs = {}
        self.namespaces = []

    def upsert(self, namespace, documents):
        self.namespaces.append(namespace)
        for d in documents:
            self.docs[(namespace, d.id)] = d

    def get_all(self, namespace, filters=None, limit=500):
        rows = [
            d for d in self.docs.values()
            if d.metadata.get("source_document_id")
            == (filters or {}).get("source_document_id")
        ]
        return rows[:limit]

    def delete(self, namespace, ids):
        for i in ids:
            self.docs.pop((namespace, i), None)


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


@pytest.mark.asyncio
async def test_two_users_same_document_id_keep_separate_chunks():
    provider = _Provider()
    w = _wrapper(provider)

    alice_ids = await _ingest_notes(w, _user_scope(ALICE), "alice notes")
    bob_ids = await _ingest_notes(w, _user_scope(BOB), "bob notes")

    assert alice_ids != bob_ids
    alice_doc = provider.docs[("ns_chunks", alice_ids[0])]
    bob_doc = provider.docs[("ns_chunks", bob_ids[0])]
    assert alice_doc.content == "alice notes"
    assert bob_doc.content == "bob notes"
    assert alice_doc.metadata["user_id"] == str(ALICE)
    assert bob_doc.metadata["user_id"] == str(BOB)


@pytest.mark.asyncio
async def test_same_user_reingest_overwrites_in_place():
    provider = _Provider()
    w = _wrapper(provider)
    scope = _user_scope(ALICE)

    first = await _ingest_notes(w, scope, "v1")
    second = await _ingest_notes(w, scope, "v2")

    assert first == second
    assert len(provider.docs) == 1
    assert provider.docs[("ns_chunks", first[0])].content == "v2"


@pytest.mark.asyncio
async def test_customer_level_writes_stay_unscoped():
    """Shared (customer-level) material keeps the unscoped key, so re-ingesting
    shared documents still overwrites in place instead of piling up copies."""
    provider = _Provider()
    w = _wrapper(provider)
    scope = _customer_scope()

    first = await _ingest_notes(w, scope, "shared v1")
    second = await _ingest_notes(w, scope, "shared v2")

    assert first == second
    assert len(provider.docs) == 1


async def _ingest_sub_chunk(wrapper, scope, text, sub_chunk_id, chunk_index=0):
    meta = [{
        "source_document_id": "notes", "chunk_index": chunk_index,
        "created_at": "", "sub_chunk_id": sub_chunk_id,
    }]
    return await wrapper.upsert_chunks_batch(
        chunks=[text], chunk_metadata=meta,
        embeddings=[[0.0, 1.0]], scope=scope,
    )


@pytest.mark.asyncio
async def test_sub_chunk_writes_of_one_document_keep_each_other():
    """Stage 0 splits a long document into sub-chunks that share one
    source_document_id and arrive as separate writes; each write must leave
    the sibling sub-chunks' rows standing instead of retiring them."""
    provider = _Provider()
    w = _wrapper(provider)
    scope = _user_scope(ALICE)

    ids_a = await _ingest_sub_chunk(w, scope, "part a", "req__chunk0")
    ids_b = await _ingest_sub_chunk(w, scope, "part b", "req__chunk1")
    ids_c = await _ingest_sub_chunk(w, scope, "part c", "req__chunk2")

    assert len(provider.docs) == 3
    contents = sorted(d.content for d in provider.docs.values())
    assert contents == ["part a", "part b", "part c"]

    # Re-ingesting one sub-chunk overwrites only its own row.
    ids_a2 = await _ingest_sub_chunk(w, scope, "part a v2", "req__chunk0")
    assert ids_a2 == ids_a
    assert len(provider.docs) == 3
    assert provider.docs[("ns_chunks", ids_b[0])].content == "part b"
    assert provider.docs[("ns_chunks", ids_c[0])].content == "part c"
    assert provider.docs[("ns_chunks", ids_a2[0])].content == "part a v2"


@pytest.mark.asyncio
async def test_sub_chunk_reingest_with_fewer_chunks_retires_own_stale_rows():
    """A sub-chunk re-ingested with fewer chunks than before still retires the
    writer's own stale rows within that same sub-chunk."""
    provider = _Provider()
    w = _wrapper(provider)
    scope = _user_scope(ALICE)

    meta_two = [
        {"source_document_id": "notes", "chunk_index": 0, "created_at": "",
         "sub_chunk_id": "req__chunk0"},
        {"source_document_id": "notes", "chunk_index": 1, "created_at": "",
         "sub_chunk_id": "req__chunk0"},
    ]
    first = await w.upsert_chunks_batch(
        chunks=["c0", "c1"], chunk_metadata=meta_two,
        embeddings=[[0.0, 1.0], [1.0, 0.0]], scope=scope,
    )
    assert len(provider.docs) == 2

    # Same sub-chunk re-ingested as a single chunk: the dropped index's row
    # goes, the sibling sub-chunk's row stays.
    second = await _ingest_sub_chunk(w, scope, "c0 v2", "req__chunk0")
    assert second == [first[0]]
    assert len(provider.docs) == 1
    assert provider.docs[("ns_chunks", second[0])].content == "c0 v2"


@pytest.mark.asyncio
async def test_plain_reingest_retires_plain_rows_but_not_sub_chunk_rows():
    """A whole-document write retires the writer's legacy plain rows for the
    document but never touches rows written under a sub-chunk id."""
    provider = _Provider()
    w = _wrapper(provider)
    scope = _user_scope(ALICE)

    plain = await w.upsert_chunks_batch(
        chunks=["whole doc v1 c0", "whole doc v1 c1"], chunk_metadata=[
            {"source_document_id": "notes", "chunk_index": 0, "created_at": ""},
            {"source_document_id": "notes", "chunk_index": 1, "created_at": ""},
        ],
        embeddings=[[0.0, 1.0], [1.0, 0.0]], scope=scope,
    )
    assert len(provider.docs) == 2

    sub = await _ingest_sub_chunk(w, scope, "part a", "req__chunk0")
    assert len(provider.docs) == 3

    # Whole-document re-ingest as a single chunk: the plain rows collapse to
    # one, the sub-chunk row survives.
    again = await _ingest_notes(w, scope, "whole doc v2")
    assert again == [plain[0]]
    assert len(provider.docs) == 2
    assert provider.docs[("ns_chunks", again[0])].content == "whole doc v2"
    assert provider.docs[("ns_chunks", sub[0])].content == "part a"


def test_chunk_scope_key_levels():
    assert _chunk_scope_key(_user_scope(ALICE)) == str(ALICE)
    assert _chunk_scope_key(_customer_scope()) == ""
