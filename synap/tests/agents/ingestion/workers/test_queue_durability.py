"""Queue durability: a claimed ingestion survives a crash or restart.

Issue #9: workers took items off Redis with a bare BRPOP and the router
moved them with a separate RPOP + LPUSH, so any deploy or crash lost the
in-flight item and its status row stayed `processing` forever. Now a claim
is an atomic BLMOVE onto a per-worker processing list, the ack removes the
item only after the result is on the next queue, and the next start of the
same (stable, index-based) worker_id re-queues whatever it finds unacked.
"""
import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from synap.cloud.agents.ingestion.workers.base import BaseIngestionWorker
from synap.tests.agents.ingestion.workers.test_base_worker import ConcreteTestWorker


pytestmark = pytest.mark.asyncio


@pytest.fixture
def worker(redis, mock_status_tracker, mock_reporting):
    """Test worker with a stable, index-style worker_id (mirrors startup.py)."""
    return ConcreteTestWorker(
        redis=redis,
        status_tracker=mock_status_tracker,
        reporting=mock_reporting,
        worker_id="test-worker-1",
    )


async def test_dequeue_claims_item_onto_processing_list(
    worker, redis, sample_payload
):
    """A claimed item leaves the input queue and sits on the processing list."""
    raw = json.dumps(sample_payload)
    await redis.lpush(worker.input_queue, raw)

    item = await worker._dequeue(timeout=1)

    assert item["ingestion_id"] == sample_payload["ingestion_id"]
    assert await redis.llen(worker.input_queue) == 0
    # The exact bytes moved onto the processing list, ready to be re-queued.
    stored = await redis.lrange(worker.processing_queue, 0, -1)
    assert stored == [raw]


async def test_ack_removes_item_from_processing_list(
    worker, redis, sample_payload
):
    """The ack is the commit point: after it, the item is fully consumed."""
    await redis.lpush(worker.input_queue, json.dumps(sample_payload))
    await worker._dequeue(timeout=1)

    await worker._ack_inflight()

    assert await redis.llen(worker.processing_queue) == 0


async def test_recover_inflight_requeues_unacked_items(
    worker, redis, sample_payload
):
    """Startup recovery drains the processing list back onto the input queue.

    This is the crash path: the previous run claimed the item and died before
    the ack, so the raw payload is still on the processing list.
    """
    raw = json.dumps(sample_payload)
    await redis.lpush(worker.processing_queue, raw)

    await worker._recover_inflight()

    assert await redis.llen(worker.processing_queue) == 0
    stored = await redis.lrange(worker.input_queue, 0, -1)
    assert stored == [raw]


async def test_run_requeues_item_when_enqueue_fails(
    worker, redis, sample_payload
):
    """A failure outside the retry envelope (next-stage enqueue) must not
    strand the claimed item on the processing list until a restart."""
    await redis.lpush(worker.input_queue, json.dumps(sample_payload))

    worker._enqueue_next = AsyncMock(side_effect=RuntimeError("redis down"))

    worker_task = asyncio.create_task(worker.run())
    await asyncio.sleep(0.5)
    await worker.stop()
    await asyncio.sleep(0.1)
    worker_task.cancel()
    try:
        await worker_task
    except asyncio.CancelledError:
        pass

    # The item was re-queued for another pass, not lost between the lists.
    assert await redis.llen(worker.processing_queue) == 0
    assert await redis.llen(worker.input_queue) == 1


async def test_cancelled_midflight_item_is_recovered_on_restart(
    worker, redis, sample_payload
):
    """A cancellation mid-flight leaves the item on the processing list; the
    next start of the same worker_id re-queues it. No DLQ, no FAILED — the
    work is not lost."""
    await redis.lpush(worker.input_queue, json.dumps(sample_payload))

    worker.process = AsyncMock(side_effect=asyncio.CancelledError)

    worker_task = asyncio.create_task(worker.run())
    await asyncio.sleep(0.5)
    try:
        await worker_task
    except asyncio.CancelledError:
        pass

    # The claim survived the cancellation...
    stored = await redis.lrange(worker.processing_queue, 0, -1)
    assert stored == [json.dumps(sample_payload)]

    # ...and the restarted worker (same stable worker_id) picks it up.
    fresh_worker = ConcreteTestWorker(
        redis=redis,
        status_tracker=worker._status,
        reporting=worker._reporting,
        worker_id=worker._worker_id,
    )
    fresh_task = asyncio.create_task(fresh_worker.run())
    await asyncio.sleep(0.5)
    await fresh_worker.stop()
    await asyncio.sleep(0.1)
    fresh_task.cancel()
    try:
        await fresh_task
    except asyncio.CancelledError:
        pass

    assert await redis.llen(fresh_worker.processing_queue) == 0
    result = await redis.brpop(fresh_worker.output_queue, timeout=1)
    assert result is not None
    _, payload = result
    assert json.loads(payload)["ingestion_id"] == sample_payload["ingestion_id"]
