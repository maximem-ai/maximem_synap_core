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


def test_chunk_scope_key_levels():
    assert _chunk_scope_key(_user_scope(ALICE)) == str(ALICE)
    assert _chunk_scope_key(_customer_scope()) == ""
