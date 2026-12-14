"""Lock lifecycle follow-ups to the token-based compaction lock (PR #84).

The gaps the token lock still had:

- Renewal conflated "lost token" with "transient Redis error", so a brief
  outage silently stopped renewal while compaction kept running without a
  confirmed lock. Transient errors are now retried until the lock's real
  expiry (measured from the last confirmed refresh), each Redis attempt is
  bounded, and protected work is aborted when ownership cannot be confirmed.
- The idle-sweep worker acquired the lock before the concurrency-slot wait,
  so a wait longer than the lock TTL outlived the lock and two compactions
  could run concurrently. The token is now taken after the slot is granted,
  and the sweep tracks pending ids so two sweeps cannot queue two tasks for
  the same conversation.
- A run aborted for a lost lock wrote no failure marker, so status reporting
  never saw the abort. The abort now records ``compaction_failed``.
- The transcript-push task returned early on empty messages while holding
  the lock, leaving it stuck until TTL. The load now runs inside the lock
  so every exit releases the owning token.
"""

import asyncio
import json
import time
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
async def test_lost_lock_abort_writes_a_failure_marker(storage):
    """The abort for a lost lock records compaction_failed for status reporting."""
    # A UUID conversation id, as the sweep sees in Postgres rows: the marker
    # key then matches what get_compaction_status() reads back.
    conv_id = "6f9619ff-8b86-d011-b42d-00c04fc964ff"

    async def holder():
        async with storage.compaction_lock(conv_id, ttl_seconds=1) as token:
            assert token
            await asyncio.sleep(5)  # protected work

    task = asyncio.create_task(holder())
    await asyncio.sleep(0.2)
    await storage.clear_compaction_in_progress(conv_id)

    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=4)
    except (asyncio.CancelledError, asyncio.TimeoutError):
        pass

    fake = await storage._get_redis()
    raw = await fake.get(f"compaction_failed:{conv_id}")
    assert raw is not None
    failure = json.loads(raw)
    assert "lock" in failure["error_message"].lower()
    assert failure["failed_at"]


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


@pytest.mark.asyncio
async def test_retry_refresh_does_not_restart_the_budget_per_failure(
    storage, monkeypatch
):
    """The retry budget runs from the last good refresh, not the first failure."""
    async def always_fail(*args, **kwargs):
        raise ConnectionError("redis down")

    monkeypatch.setattr(storage, "_refresh_compaction_lock_strict", always_fail)

    # A deadline already in the past: the lock has expired, so no attempt
    # may be made and no time may be spent sleeping between retries.
    start = time.monotonic()
    assert await storage._retry_refresh_within_ttl(
        "conv-1", "tok", ttl_seconds=1, deadline=start - 0.01
    ) is False
    assert time.monotonic() - start < 0.5


@pytest.mark.asyncio
async def test_retry_refresh_bounds_each_redis_call(storage, monkeypatch):
    """A hung Redis call cannot run past the lock's real expiry."""
    async def hung(*args, **kwargs):
        await asyncio.sleep(30)

    monkeypatch.setattr(storage, "_refresh_compaction_lock_strict", hung)

    start = time.monotonic()
    assert await storage._retry_refresh_within_ttl(
        "conv-1", "tok", ttl_seconds=1, deadline=start + 0.3
    ) is False
    # The hung call was cut off at the deadline, not at its own 30s pace.
    assert time.monotonic() - start < 5


# --- worker: acquire after the slot, one queued task per conversation -------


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
async def test_two_sweeps_queue_only_one_task_per_conversation(
    storage, mock_manager, monkeypatch
):
    """A second sweep cannot queue a second task while the first is queued."""
    worker = _make_worker(storage, mock_manager)
    conv = {
        "conversation_id": "conv-1",
        "instance_id": "inst",
        "last_message_at": None,
    }
    messages = [{"role": "user", "content": "hi"}]
    monkeypatch.setattr(
        worker,
        "_should_compact_conversation",
        AsyncMock(return_value=(True, CompactionTriggerType.IDLE_PERIOD)),
    )
    monkeypatch.setattr(worker, "_load_messages", AsyncMock(return_value=messages))

    compact_running = asyncio.Event()
    release_compact = asyncio.Event()

    async def blocking_compact(*args, **kwargs):
        compact_running.set()
        await release_compact.wait()

    mock_manager.compact = AsyncMock(side_effect=blocking_compact)

    # Two sweeps (regular and backlog) see the same conversation at once.
    first, second = await asyncio.gather(
        worker._check_and_compact([conv]),
        worker._check_and_compact([conv]),
    )

    await asyncio.wait_for(compact_running.wait(), timeout=5)
    assert mock_manager.compact.await_count == 1
    assert len(first) + len(second) == 1

    release_compact.set()
    await asyncio.gather(*first, *second)
    await asyncio.sleep(0.05)

    # The claim is released with the task, so the next sweep can queue again.
    assert worker._pending_compactions == set()
    assert mock_manager.compact.await_count == 1


@pytest.mark.asyncio
async def test_pending_claim_released_when_no_messages_found(
    storage, mock_manager, monkeypatch
):
    """The empty-messages path must not leave the conversation claimed."""
    worker = _make_worker(storage, mock_manager)
    conv = {
        "conversation_id": "conv-1",
        "instance_id": "inst",
        "last_message_at": None,
    }
    monkeypatch.setattr(
        worker,
        "_should_compact_conversation",
        AsyncMock(return_value=(True, CompactionTriggerType.IDLE_PERIOD)),
    )
    monkeypatch.setattr(worker, "_load_messages", AsyncMock(return_value=[]))

    await worker._check_and_compact([conv])

    assert worker._pending_compactions == set()
    mock_manager.compact.assert_not_awaited()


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
