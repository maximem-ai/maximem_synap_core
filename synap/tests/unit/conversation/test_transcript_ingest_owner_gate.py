"""Unit tests for the transcript-ingest ownership gate.

`ingest_transcript` used to enter its existing-row branches — the duplicate
re-push and the streamed-turn promotion — before any ownership check, so a
caller supplying another user's conversation_id could finalize that
conversation, overwrite its hash and metadata, and re-enqueue its extraction
without ever seeing the 403 that `record_transcript`'s
`ensure_conversation` would have raised. The gate now runs before those
branches.

Tests use mocked module collaborators and a mocked ingestion manager; no
live Postgres or Redis is needed.
"""

import os
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

os.environ.setdefault("SYNAP_EDITION", "core")

import pytest
from fastapi import HTTPException

from synap.cloud.application.sdk_api.sdk_auth import SDKAuthContext
from synap.cloud.application.sdk_api import sdk_conversations


CONV_ID = "caadeafd-fdfc-4cc0-85e4-3f4de2aac07f"
TRANSCRIPT = "User: hi\nAssistant: hello"


def _make_auth():
    return SDKAuthContext(
        client_id="client-1",
        instance_id="inst-1",
        credential_id=uuid.uuid4(),
    )


def _make_request(user_id):
    return sdk_conversations.TranscriptIngestRequest(
        conversation_id=CONV_ID,
        user_id=user_id,
        transcript=TRANSCRIPT,
    )


def _make_ingestion_manager():
    manager = MagicMock()
    manager.ingest_document = AsyncMock(
        return_value=MagicMock(ingestion_id="ing-123")
    )
    return manager


def _make_tracker():
    tracker = MagicMock()
    tracker.set_last_ingestion_id = AsyncMock()
    tracker.finalize_transcript = AsyncMock()
    return tracker


def _hash_of(transcript):
    turns = sdk_conversations._split_string_transcript(transcript)
    return sdk_conversations._canonical_transcript_hash(turns)


async def _run_ingest(request, auth, ingestion_manager, patches):
    """Call ingest_transcript with the module collaborators patched out."""
    with patches():
        return await sdk_conversations.ingest_transcript(
            request=request, auth=auth, ingestion_manager=ingestion_manager
        )


def _patched(gate_row, tracker):
    """Patch every module-level collaborator except the gate under test.

    `_load_conversation_gate_row` is NOT patched here by the caller's choice
    — it is patched with `gate_row` — and the b2c / isolation / scope
    resolution are stubbed so the request reaches the idempotency gate.
    """
    def _patches():
        return patch.multiple(
            sdk_conversations,
            _b2c_check=AsyncMock(return_value=None),
            _load_user_context_isolation=AsyncMock(
                return_value="equals_customer"
            ),
            _resolve_scope=AsyncMock(return_value=MagicMock()),
            _load_conversation_gate_row=AsyncMock(return_value=gate_row),
            _has_compacted_context=AsyncMock(return_value=True),
            _retry_missing_summary_for_user=AsyncMock(return_value=None),
            _get_tracker=MagicMock(return_value=tracker),
        )

    return _patches


class TestTranscriptIngestOwnerGate:
    """The ownership check must run before the existing-row branches."""

    @pytest.mark.asyncio
    async def test_foreign_owner_duplicate_push_is_refused_403(self):
        """A duplicate re-push for a conversation whose stored row names
        another user raises 403 instead of returning status="duplicate"."""
        row = ("some-hash", 5, "ing-1", CONV_ID, "user-a", None)
        request = _make_request("user-b")

        with _patched(row, _make_tracker())():
            with pytest.raises(HTTPException) as exc_info:
                await sdk_conversations.ingest_transcript(
                    request=request,
                    auth=_make_auth(),
                    ingestion_manager=_make_ingestion_manager(),
                )

        assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    async def test_gate_fires_before_any_extraction_is_enqueued(self):
        """The refusal happens at the gate: no extraction document is built
        or enqueued for the foreign conversation."""
        row = ("some-hash", 5, "ing-1", CONV_ID, "user-a", None)
        ingestion_manager = _make_ingestion_manager()

        with _patched(row, _make_tracker())():
            with pytest.raises(HTTPException):
                await sdk_conversations.ingest_transcript(
                    request=_make_request("user-b"),
                    auth=_make_auth(),
                    ingestion_manager=ingestion_manager,
                )

        ingestion_manager.ingest_document.assert_not_called()

    @pytest.mark.asyncio
    async def test_matching_owner_duplicate_push_still_succeeds(self):
        """The owner's own duplicate re-push is unchanged: same transcript,
        same user — the duplicate branch answers as before."""
        row = (_hash_of(TRANSCRIPT), 5, "ing-1", CONV_ID, "user-1", None)
        tracker = _make_tracker()

        response = await _run_ingest(
            _make_request("user-1"),
            _make_auth(),
            _make_ingestion_manager(),
            _patched(row, tracker),
        )

        assert response.status == "duplicate"
        assert response.turns_recorded == 5

    @pytest.mark.asyncio
    async def test_blank_stored_owner_passes_for_backward_compatibility(self):
        """A row written before identity was recorded has no owner to
        compare against: the gate passes it, same semantics as
        `ensure_conversation`."""
        row = (_hash_of(TRANSCRIPT), 5, "ing-1", CONV_ID, None, None)
        tracker = _make_tracker()

        response = await _run_ingest(
            _make_request("user-1"),
            _make_auth(),
            _make_ingestion_manager(),
            _patched(row, tracker),
        )

        assert response.status == "duplicate"


class TestGateComparesBothIdentityColumns:
    """Review follow-up: the gate compared user_id only. A caller who
    matched on user_id but named a different customer was waved through,
    and an empty caller user_id slipped past the comparison entirely."""

    @pytest.mark.asyncio
    async def test_foreign_customer_is_refused_403(self):
        """Same user, different customer: the duplicate branch must not
        hand back the other customer's conversation."""
        row = (_hash_of(TRANSCRIPT), 5, "ing-1", CONV_ID, "user-1", "cust-x")
        request = _make_request("user-1")

        with _patched(row, _make_tracker())():
            with pytest.raises(HTTPException) as exc_info:
                await sdk_conversations.ingest_transcript(
                    request=request,
                    auth=_make_auth(),
                    ingestion_manager=_make_ingestion_manager(),
                )

        assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    async def test_matching_customer_duplicate_push_still_succeeds(self):
        """Both columns match: the duplicate branch answers as before."""
        row = (_hash_of(TRANSCRIPT), 5, "ing-1", CONV_ID, "user-1", "user-1")
        tracker = _make_tracker()

        response = await _run_ingest(
            _make_request("user-1"),
            _make_auth(),
            _make_ingestion_manager(),
            _patched(row, tracker),
        )

        assert response.status == "duplicate"

    @pytest.mark.asyncio
    async def test_blank_stored_customer_passes(self):
        """A row written before the customer was recorded has nothing to
        compare: the gate passes it, same as the blank-owner case."""
        row = (_hash_of(TRANSCRIPT), 5, "ing-1", CONV_ID, "user-1", None)
        tracker = _make_tracker()

        response = await _run_ingest(
            _make_request("user-1"),
            _make_auth(),
            _make_ingestion_manager(),
            _patched(row, tracker),
        )

        assert response.status == "duplicate"

    @pytest.mark.asyncio
    async def test_b2c_collapse_uses_the_user_id_as_the_customer(self):
        """On B2C the route collapses customer_id := user_id before the
        gate, so the effective customer is the caller's user id even when
        the request names a different one. A row stored with the collapsed
        form therefore matches, where comparing the raw request customer
        would refuse the owner their own conversation."""
        row = (_hash_of(TRANSCRIPT), 5, "ing-1", CONV_ID, "user-1", "user-1")
        tracker = _make_tracker()
        request = _make_request("user-1")
        request.customer_id = "cust-web"

        response = await _run_ingest(
            request,
            _make_auth(),
            _make_ingestion_manager(),
            _patched(row, tracker),
        )

        assert response.status == "duplicate"

    @pytest.mark.asyncio
    async def test_empty_user_id_is_refused_400(self):
        """A whitespace-only user_id used to slip past the comparison (the
        model's min_length=1 admits it). The route refuses it up front."""
        request = _make_request("   ")

        with _patched(("some-hash", 5, "ing-1", CONV_ID, "user-a", None),
                      _make_tracker())():
            with pytest.raises(HTTPException) as exc_info:
                await sdk_conversations.ingest_transcript(
                    request=request,
                    auth=_make_auth(),
                    ingestion_manager=_make_ingestion_manager(),
                )

        assert exc_info.value.status_code == 400
