"""Token-based compaction lock semantics (issue #17).

The lock must be safe against two failure modes:

- A run whose lock expired mid-run (slow model) must not delete the next
  run's lock when it finishes — release is compare-and-delete on the
  owning token.
- Two concurrent compactions must not both acquire: the SET NX is the
  single gate, and renewal keeps a long run from losing the lock.
"""

import asyncio

import pytest
import fakeredis.aioredis

from synap.cloud.application.compaction.storage import CompactionStorage


@pytest.fixture
def storage(monkeypatch):
    s = CompactionStorage()
    fake = fakeredis.aioredis.FakeRedis(decode_responses=True)

    async def _get_redis():
        return fake

    monkeypatch.setattr(s, "_get_redis", _get_redis)
    return s


@pytest.mark.asyncio
async def test_second_acquire_while_held_returns_none(storage):
    token = await storage.set_compaction_in_progress("conv-1")
    assert token

    assert await storage.set_compaction_in_progress("conv-1") is None


@pytest.mark.asyncio
async def test_release_with_a_foreign_token_does_not_delete_the_lock(storage):
    first = await storage.set_compaction_in_progress("conv-1")
    # The first run's lock expired and a second run took over.
    await storage.clear_compaction_in_progress("conv-1")  # simulate expiry cleanup
    second = await storage.set_compaction_in_progress("conv-1")
    assert second and second != first

    # The expired first run finishes and tries to release with its token.
    await storage.clear_compaction_in_progress("conv-1", first)
    assert await storage.is_compaction_in_progress("conv-1") is True

    # The owning run releases its own lock.
    await storage.clear_compaction_in_progress("conv-1", second)
    assert await storage.is_compaction_in_progress("conv-1") is False


@pytest.mark.asyncio
async def test_refresh_extends_ttl_only_for_the_owner(storage):
    token = await storage.set_compaction_in_progress("conv-1", ttl_seconds=120)
    assert await storage.refresh_compaction_lock("conv-1", token, 120) is True
    assert await storage.refresh_compaction_lock("conv-1", "not-the-owner", 120) is False


@pytest.mark.asyncio
async def test_compaction_lock_context_manager_yields_none_when_held(storage):
    async with storage.compaction_lock("conv-1") as first:
        assert first
        async with storage.compaction_lock("conv-1") as second:
            assert second is None
    assert await storage.is_compaction_in_progress("conv-1") is False


@pytest.mark.asyncio
async def test_expired_run_cannot_release_through_the_context_manager(storage, monkeypatch):
    # First run acquires with a tiny TTL that expires while it works.
    first_completed = False

    async def first_run():
        nonlocal first_completed
        async with storage.compaction_lock("conv-1", ttl_seconds=1) as first_token:
            assert first_token
            # The lock expires and a second run takes over before the first
            # run's context manager exits.
            await asyncio.sleep(3)
            first_completed = True

    task = asyncio.create_task(first_run())
    await asyncio.sleep(1.1)
    second_token = await storage.set_compaction_in_progress("conv-1")
    assert second_token

    # The renewal loop sees the loss and cancels the first run: an expired
    # run must not keep writing without its lock.
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=4)
    except (asyncio.CancelledError, asyncio.TimeoutError):
        pass
    assert first_completed is False

    # The first run's exit must not have deleted the second run's lock.
    assert await storage.is_compaction_in_progress("conv-1") is True
    await storage.clear_compaction_in_progress("conv-1", second_token)


@pytest.mark.asyncio
async def test_held_lock_renews_so_a_slow_run_keeps_its_lock(storage, monkeypatch):
    token = await storage.set_compaction_in_progress("conv-1", ttl_seconds=2)
    async with storage.held_compaction_lock("conv-1", token, ttl_seconds=2):
        # Renewal runs every second; by the time two base TTLs have passed a
        # non-renewed lock would be long gone.
        await asyncio.sleep(2.2)
        assert await storage.is_compaction_in_progress("conv-1") is True
    assert await storage.is_compaction_in_progress("conv-1") is False
