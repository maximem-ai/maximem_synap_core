"""Unit tests for the conversation identity guards (PR #80 review follow-ups).

Four guards are exercised here:

- `_verify_conversation_ownership(user_id=...)` — the sdk_compaction
  ownership check must compare the caller's user_id, not merely the
  authenticated instance;
- `_conversation_matches_identity` — the compaction-storage reads verify
  the conversation's owner against both identity columns;
- the sdk_compaction routes — a foreign user_id gets a 403 before any
  compaction data leaves the store.

Read-side protection (the fetch route and the retrieval path) is PR #89's
owner check; this PR keeps to the write side.

Tests use mocked sessions and module collaborators; no live Postgres or
Redis is needed.
"""

import os
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

os.environ.setdefault("SYNAP_EDITION", "core")

import pytest
from fastapi import HTTPException

from synap.cloud.application.sdk_api.sdk_auth import SDKAuthContext
from synap.cloud.application.sdk_api import sdk_compaction, sdk_conversations


CONV_ID = "caadeafd-fdfc-4cc0-85e4-3f4de2aac07f"


def _make_auth():
    return SDKAuthContext(
        client_id="client-1",
        instance_id="inst-1",
        credential_id=uuid.uuid4(),
    )


class _FakeResult:
    """A SQLAlchemy result standing in for `session.execute(...)`."""

    def __init__(self, scalar=None, row=None):
        self._scalar = scalar
        self._row = row

    def scalar(self):
        return self._scalar

    def first(self):
        return self._row


class _FakeSession:
    def __init__(self, result):
        self._result = result
        self.executed = []

    async def execute(self, *args, **kwargs):
        self.executed.append((args, kwargs))
        return self._result


# ---------------------------------------------------------------------------
# _verify_conversation_ownership
# ---------------------------------------------------------------------------


def _ownership_sql_of(session):
    """The SQL text of the first executed statement (for assertions)."""
    args = session.executed[0][0]
    return str(args[0])


class TestVerifyConversationOwnership:
    @pytest.mark.asyncio
    async def test_instance_match_without_user_id_passes(self):
        session = _FakeSession(_FakeResult(scalar=1))
        ok = await sdk_compaction._verify_conversation_ownership(
            session, CONV_ID, "inst-1"
        )
        assert ok is True
        # No user filter in the SQL when none was given.
        assert ":uid" not in _ownership_sql_of(session)

    @pytest.mark.asyncio
    async def test_matching_user_passes(self):
        session = _FakeSession(_FakeResult(scalar=1))
        ok = await sdk_compaction._verify_conversation_ownership(
            session, CONV_ID, "inst-1", user_id="user-1"
        )
        assert ok is True
        assert ":uid" in _ownership_sql_of(session)

    @pytest.mark.asyncio
    async def test_foreign_user_fails(self):
        # The row exists for the instance but names another user: the
        # COUNT over the user-filtered query comes back 0.
        session = _FakeSession(_FakeResult(scalar=0))
        ok = await sdk_compaction._verify_conversation_ownership(
            session, CONV_ID, "inst-1", user_id="user-b"
        )
        assert ok is False

    @pytest.mark.asyncio
    async def test_blank_stored_user_passes(self):
        # The user filter accepts a blank stored user_id (rows written
        # before identity was recorded); the COUNT comes back 1.
        session = _FakeSession(_FakeResult(scalar=1))
        ok = await sdk_compaction._verify_conversation_ownership(
            session, CONV_ID, "inst-1", user_id="user-1"
        )
        assert ok is True

    @pytest.mark.asyncio
    async def test_missing_conversation_fails(self):
        session = _FakeSession(_FakeResult(scalar=0))
        ok = await sdk_compaction._verify_conversation_ownership(
            session, CONV_ID, "inst-1", user_id="user-1"
        )
        assert ok is False

    @pytest.mark.asyncio
    async def test_blank_conversation_id_fails_without_db(self):
        session = _FakeSession(_FakeResult(scalar=1))
        ok = await sdk_compaction._verify_conversation_ownership(
            session, "", "inst-1"
        )
        assert ok is False
        assert session.executed == []


# ---------------------------------------------------------------------------
# _conversation_matches_identity
# ---------------------------------------------------------------------------


def _storage_with_session(result):
    """Patch the storage module's session factory to hand out one fake
    session, and build a storage instance without its I/O constructor."""
    from synap.cloud.application.compaction import storage as storage_module

    session = _FakeSession(result)

    class _FakeCtx:
        def __init__(self, inner):
            self._inner = inner

        async def __aenter__(self):
            return self._inner

        async def __aexit__(self, *exc):
            return False

    factory = MagicMock(return_value=lambda: _FakeCtx(session))

    instance = storage_module.CompactionStorage.__new__(
        storage_module.CompactionStorage
    )
    return instance, patch.object(
        storage_module, "get_session_factory", factory
    ), session


class TestConversationMatchesIdentity:
    @pytest.mark.asyncio
    async def test_no_filters_is_true_without_touching_the_db(self):
        instance, patcher, session = _storage_with_session(
            _FakeResult(row=None)
        )
        with patcher:
            ok = await instance._conversation_matches_identity(
                CONV_ID, user_id=None, customer_id=None
            )
        assert ok is True
        assert session.executed == []

    @pytest.mark.asyncio
    async def test_matching_user_passes(self):
        instance, patcher, _ = _storage_with_session(
            _FakeResult(row=(1,))
        )
        with patcher:
            ok = await instance._conversation_matches_identity(
                CONV_ID, user_id="user-1", customer_id=None
            )
        assert ok is True

    @pytest.mark.asyncio
    async def test_foreign_user_fails(self):
        instance, patcher, _ = _storage_with_session(
            _FakeResult(row=None)
        )
        with patcher:
            ok = await instance._conversation_matches_identity(
                CONV_ID, user_id="user-b", customer_id=None
            )
        assert ok is False

    @pytest.mark.asyncio
    async def test_matching_customer_passes_and_foreign_fails(self):
        instance, patcher, session = _storage_with_session(
            _FakeResult(row=(1,))
        )
        with patcher:
            ok = await instance._conversation_matches_identity(
                CONV_ID, user_id=None, customer_id="cust-1"
            )
        assert ok is True
        assert ":cust" in str(session.executed[0][0][0])

        instance2, patcher2, _ = _storage_with_session(_FakeResult(row=None))
        with patcher2:
            ok = await instance2._conversation_matches_identity(
                CONV_ID, user_id=None, customer_id="cust-other"
            )
        assert ok is False


# ---------------------------------------------------------------------------
# sdk_compaction routes
# ---------------------------------------------------------------------------


def _patch_compaction_storage():
    """A storage double whose reads return None (no compaction found)."""
    storage = MagicMock()
    storage.get_latest = AsyncMock(return_value=None)
    storage.get_version = AsyncMock(return_value=None)
    storage.load_conversation_messages = AsyncMock(return_value=[])
    return patch.object(sdk_compaction, "_storage", storage)


class TestSdkCompactionRoutes:
    @pytest.mark.asyncio
    async def test_compacted_context_foreign_user_is_refused_403(self):
        # COUNT comes back 0 for the foreign user: the route must answer
        # 403 before touching the store.
        session = _FakeSession(_FakeResult(scalar=0))
        with _patch_compaction_storage():
            with pytest.raises(HTTPException) as exc_info:
                await sdk_compaction.get_compacted_context(
                    conversation_id=CONV_ID,
                    version=None,
                    format="structured",
                    user_id="user-b",
                    auth=_make_auth(),
                    session=session,
                )
        assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    async def test_compacted_context_matching_user_passes_the_gate(self):
        # Matching user: the gate passes and the route proceeds to the
        # store, which has no compaction — the answer is the 404 "not
        # compacted yet", not the 403.
        session = _FakeSession(_FakeResult(scalar=1))
        with _patch_compaction_storage():
            with pytest.raises(HTTPException) as exc_info:
                await sdk_compaction.get_compacted_context(
                    conversation_id=CONV_ID,
                    version=None,
                    format="structured",
                    user_id="user-1",
                    auth=_make_auth(),
                    session=session,
                )
        assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_conversation_turns_foreign_user_is_refused_403(self):
        session = _FakeSession(_FakeResult(scalar=0))
        with _patch_compaction_storage():
            with pytest.raises(HTTPException) as exc_info:
                await sdk_compaction.get_conversation_turns(
                    conversation_id=CONV_ID,
                    start=1,
                    limit=200,
                    user_id="user-b",
                    auth=_make_auth(),
                    session=session,
                )
        assert exc_info.value.status_code == 403


class TestRecordMessageRefusesBlankUserId:
    """A blank user_id on /messages used to be accepted: the ownership gates
    compare the caller's id against the stored row, and a blank caller id
    would either claim a legacy row or slip past the comparison. The route
    refuses it up front, same as /conversations/ingest."""

    @pytest.mark.asyncio
    async def test_whitespace_user_id_is_refused_400(self):
        request = sdk_conversations.RecordMessageRequest(
            conversation_id=CONV_ID,
            role="user",
            content="hello",
            user_id="   ",
        )

        with patch.object(
            sdk_conversations, "_get_tracker"
        ) as tracker_mock:
            with pytest.raises(HTTPException) as exc_info:
                await sdk_conversations.record_message(
                    request=request, auth=_make_auth()
                )

        assert exc_info.value.status_code == 400
        tracker_mock.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_user_id_is_refused_400(self):
        request = sdk_conversations.RecordMessageRequest(
            conversation_id=CONV_ID,
            role="user",
            content="hello",
            user_id="",
        )

        with patch.object(
            sdk_conversations, "_get_tracker"
        ) as tracker_mock:
            with pytest.raises(HTTPException) as exc_info:
                await sdk_conversations.record_message(
                    request=request, auth=_make_auth()
                )

        assert exc_info.value.status_code == 400
        tracker_mock.assert_not_called()


class TestRecordMessageRefusesForeignConversationB2C:
    """On a B2C instance (equals_customer) the effective customer is the
    user id: a caller recording into another user's conversation collapses
    to a different customer and must be refused, not appended. Route-level
    guard next to the blank-user_id refusals above."""

    @pytest.mark.asyncio
    async def test_b2c_caller_on_foreign_conversation_is_refused_403(self):
        request = sdk_conversations.RecordMessageRequest(
            conversation_id=CONV_ID,
            role="user",
            content="hello",
            user_id="user-a",
        )

        tracker_mock = MagicMock()
        tracker_mock.ensure_conversation = AsyncMock(
            side_effect=sdk_conversations.ConversationOwnershipError(
                "conversation owned by another user"
            )
        )

        with patch.object(
            sdk_conversations, "_get_tracker", return_value=tracker_mock
        ), patch.object(
            sdk_conversations, "_load_user_context_isolation",
            new=AsyncMock(return_value="equals_customer"),
        ), patch.object(
            sdk_conversations, "_b2c_check", new=AsyncMock(return_value=None)
        ):
            with pytest.raises(HTTPException) as exc_info:
                await sdk_conversations.record_message(
                    request=request, auth=_make_auth()
                )

        assert exc_info.value.status_code == 403
        # The foreign write never reached the message path.
        tracker_mock.record_message.assert_not_called()
