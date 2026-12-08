"""Lock lifecycle follow-ups to the token-based compaction lock (PR #84).

Three gaps the token lock still had:

- Renewal conflated "lost token" with "transient Redis error", so a brief
  outage silently stopped renewal while compaction kept running without a
  confirmed lock. Transient errors are now retried until the TTL budget is
  spent, and protected work is aborted when ownership cannot be confirmed.
- The idle-sweep worker acquired the lock before the concurrency-slot wait,
  so a wait longer than the lock TTL outlived the lock and two compactions
  could run concurrently. The token is now taken after the slot is granted
  and re-verified before the protected work starts.
- The transcript-push task returned early on empty messages while holding
  the lock, leaving it stuck until TTL. The load now runs inside the lock
  so every exit releases the owning token.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import fakeredis.aioredis

from synap.cloud.application.compaction.interfaces import CompactionTriggerType
from synap.cloud.application.compaction.storage import CompactionStorage


@pytest.fixture
def storage(monkeypatch):
    s = CompactionStorage()
    fake = fakeredis.aioredis.FakeRedis(decode_responses=True)

    async def _get_redis():
        return fake

    monkeypatch.setattr(s, "_get_redis", _get_redis)
    return s


@pytest.fixture
def mock_manager():
    return SimpleNamespace(
        compact=AsyncMock(
            return_value=SimpleNamespace(
                metadata=SimpleNamespace(compression_ratio=0.5)
            )
        )
    )


def _make_worker(storage, manager):
    from synap.cloud.application.compaction.worker import CompactionWorker

    worker = CompactionWorker()
    worker.storage = storage
    worker.manager = manager
    return worker


# --- renewal: transient errors vs. a verifiably lost token -------------------


@pytest.mark.asyncio
async def test_lost_lock_aborts_protected_work(storage):
    """A token verifiably gone mid-run cancels the work that ran under it."""
    completed = False

    async def holder():
        nonlocal completed
        async with storage.compaction_lock("conv-1", ttl_seconds=1) as token:
            assert token
            await asyncio.sleep(5)  # protected work
            completed = True

    task = asyncio.create_task(holder())
    await asyncio.sleep(0.2)
    # The lock expired and another run took it (or it was released).
    await storage.clear_compaction_in_progress("conv-1")

    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=4)
    except (asyncio.CancelledError, asyncio.TimeoutError):
        pass
    assert completed is False
    assert await storage.is_compaction_in_progress("conv-1") is False


@pytest.mark.asyncio
async def test_transient_refresh_error_is_retried_within_ttl(storage, monkeypatch):
    """A transient Redis error retries instead of silently dropping renewal."""
    strict = storage._refresh_compaction_lock_strict
    calls = {"n": 0}

    async def flaky(conversation_id, token, ttl_seconds):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("redis blip")
        return await strict(conversation_id, token, ttl_seconds)

    monkeypatch.setattr(storage, "_refresh_compaction_lock_strict", flaky)

    completed = False

    async def holder():
        nonlocal completed
        # ttl=3s: the first tick (1s) errors, the retry (1.5s) recovers well
        # before the lock would expire (3s).
        async with storage.compaction_lock("conv-1", ttl_seconds=3) as token:
            assert token
            await asyncio.sleep(2.5)  # spans two renewal ticks
            completed = True

    await asyncio.wait_for(holder(), timeout=10)
    assert completed is True
    # First tick errored and the in-TTL retry recovered on the next attempt.
    assert calls["n"] >= 2


@pytest.mark.asyncio
async def test_refresh_errors_past_the_ttl_abort_protected_work(
    storage, monkeypatch
):
    """When ownership stays unconfirmable until the TTL budget is spent, abort."""
    completed = False

    async def always_fail(conversation_id, token, ttl_seconds):
        raise ConnectionError("redis down")

    monkeypatch.setattr(storage, "_refresh_compaction_lock_strict", always_fail)

    async def holder():
        nonlocal completed
        async with storage.compaction_lock("conv-1", ttl_seconds=1) as token:
            assert token
            await asyncio.sleep(6)
            completed = True

    task = asyncio.create_task(holder())
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=5)
    except (asyncio.CancelledError, asyncio.TimeoutError):
        pass
    assert completed is False


# --- worker: acquire after the slot, re-verify before the work ---------------


@pytest.mark.asyncio
async def test_no_lock_held_while_waiting_for_the_slot(storage, mock_manager):
    """The slot wait runs lock-free; the token is taken only after the grant."""
    worker = _make_worker(storage, mock_manager)
    messages = [{"role": "user", "content": "hi"}]

    # Occupy the only concurrency slot so the spawned task must wait.
    await worker._semaphore.acquire()
    task = asyncio.create_task(
        worker._bounded_compact(
            conversation_id="conv-1",
            instance_id="inst",
            messages=messages,
            trigger=CompactionTriggerType.IDLE_PERIOD,
        )
    )
    await asyncio.sleep(0.2)

    # Waiting for the slot: no lock may be held — a token taken here could
    # outlive the lock TTL and let a second compaction start.
    assert await storage.is_compaction_in_progress("conv-1") is False

    worker._semaphore.release()
    await asyncio.wait_for(task, timeout=10)

    # After the grant the lock was acquired, used, and released.
    assert mock_manager.compact.await_count == 1
    assert await storage.is_compaction_in_progress("conv-1") is False


@pytest.mark.asyncio
async def test_compaction_aborts_when_lock_cannot_be_reverified(
    storage, mock_manager, monkeypatch
):
    """Ownership is re-confirmed after the slot wait; otherwise nothing runs."""
    worker = _make_worker(storage, mock_manager)
    monkeypatch.setattr(
        storage, "refresh_compaction_lock", AsyncMock(return_value=False)
    )

    await worker._compact_conversation(
        conversation_id="conv-1",
        instance_id="inst",
        messages=[{"role": "user", "content": "hi"}],
        trigger=CompactionTriggerType.IDLE_PERIOD,
    )

    mock_manager.compact.assert_not_awaited()
    assert await storage.is_compaction_in_progress("conv-1") is False


# --- transcript push: every exit releases the owning token -------------------


@pytest.mark.asyncio
async def test_empty_transcript_releases_the_lock(storage, mock_manager):
    """The empty-messages early return must not strand the lock until TTL."""
    monkeypatch_load = AsyncMock(return_value=[])
    storage.load_conversation_messages = monkeypatch_load

    token = await storage.set_compaction_in_progress("conv-1")
    assert token

    from synap.cloud.application.sdk_api.sdk_conversations import (
        _run_transcript_compaction,
    )

    await _run_transcript_compaction(
        mock_manager, storage, "conv-1", "inst", None, None, None,
        lock_token=token,
    )

    mock_manager.compact.assert_not_awaited()
    assert await storage.is_compaction_in_progress("conv-1") is False


@pytest.mark.asyncio
async def test_message_load_failure_releases_the_lock(storage, mock_manager):
    """A failed message load releases the lock on its way through the CM."""
    storage.load_conversation_messages = AsyncMock(
        side_effect=RuntimeError("database down")
    )

    token = await storage.set_compaction_in_progress("conv-1")
    assert token

    from synap.cloud.application.sdk_api.sdk_conversations import (
        _run_transcript_compaction,
    )

    await _run_transcript_compaction(
        mock_manager, storage, "conv-1", "inst", None, None, None,
        lock_token=token,
    )

    mock_manager.compact.assert_not_awaited()
    assert await storage.is_compaction_in_progress("conv-1") is False
