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
from unittest.mock import AsyncMock, patch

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


class IndexTestWorker(ConcreteTestWorker):
    """Test worker that opts into retired-worker recovery (mirrors the stage workers)."""

    WORKER_COUNT_ENV = "STAGE1_WORKER_COUNT"


async def _make_index_worker(redis, mock_status_tracker, mock_reporting, index=0):
    return IndexTestWorker(
        redis=redis,
        status_tracker=mock_status_tracker,
        reporting=mock_reporting,
        worker_id=f"stage1-worker-{index}",
    )


async def test_recovery_survives_interruption_between_moves(
    worker, redis, sample_payload
):
    """Recovery is atomic per item: an interruption loses and duplicates nothing.

    The RPOP + LPUSH pair this recovery used to run had a window between the
    two calls where the item sat on neither list — a crash there lost the
    very item recovery exists to save. LMOVE closes it: the item is either
    still on the processing list or already back on the input queue.
    """
    raw_a = json.dumps({**sample_payload, "n": 1})
    raw_b = json.dumps({**sample_payload, "n": 2})
    await redis.lpush(worker.processing_queue, raw_a, raw_b)

    real_lmove = redis.lmove
    calls = {"n": 0}

    async def flaky_lmove(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return await real_lmove(*args, **kwargs)
        raise ConnectionError("redis connection dropped mid-recovery")

    with patch.object(worker._redis, "lmove", flaky_lmove):
        await worker._recover_inflight()

    # The first move landed; the second item never left the processing list.
    on_input = await redis.lrange(worker.input_queue, 0, -1)
    assert sorted(on_input) == sorted([raw_a, raw_b][:1])
    on_processing = await redis.lrange(worker.processing_queue, 0, -1)
    assert sorted(on_processing) == sorted([raw_a, raw_b][1:])

    # The restarted recovery finishes the job — nothing lost, nothing duplicated.
    await worker._recover_inflight()
    on_input = await redis.lrange(worker.input_queue, 0, -1)
    assert sorted(on_input) == [raw_a, raw_b]
    assert await redis.llen(worker.processing_queue) == 0


async def test_recovery_drains_retired_worker_queues(
    redis, mock_status_tracker, mock_reporting, sample_payload, monkeypatch
):
    """A scaled-down restart re-queues work stranded on retired workers' lists.

    With STAGE1_WORKER_COUNT=1, lists of stage1-worker-1 and beyond belong to
    workers that will never start again; their items would stay stuck forever.
    """
    monkeypatch.setenv("STAGE1_WORKER_COUNT", "1")
    worker = await _make_index_worker(redis, mock_status_tracker, mock_reporting)

    raw_own = json.dumps({**sample_payload, "n": 1})
    raw_retired1 = json.dumps({**sample_payload, "n": 2})
    raw_retired2 = json.dumps({**sample_payload, "n": 3})
    raw_other_stage = json.dumps({**sample_payload, "n": 4})
    await redis.lpush(worker.processing_queue, raw_own)
    await redis.lpush(
        f"{BaseIngestionWorker.PROCESSING_KEY_PREFIX}:stage1-worker-1", raw_retired1
    )
    await redis.lpush(
        f"{BaseIngestionWorker.PROCESSING_KEY_PREFIX}:stage1-worker-2", raw_retired2
    )
    # Another stage's list must never be touched by a stage1 worker's scan.
    await redis.lpush(
        f"{BaseIngestionWorker.PROCESSING_KEY_PREFIX}:stage23-worker-0", raw_other_stage
    )

    await worker._recover_inflight()

    on_input = await redis.lrange(worker.input_queue, 0, -1)
    assert sorted(on_input) == sorted([raw_own, raw_retired1, raw_retired2])
    assert await redis.lrange(
        f"{BaseIngestionWorker.PROCESSING_KEY_PREFIX}:stage23-worker-0", 0, -1
    ) == [raw_other_stage]


async def test_recovery_never_reclaims_live_worker_queues(
    redis, mock_status_tracker, mock_reporting, sample_payload, monkeypatch
):
    """Retired-worker recovery skips lists owned by live workers.

    An item on a live worker's processing list is in-flight right now, not
    orphaned — reclaiming it would double-process the work.
    """
    monkeypatch.setenv("STAGE1_WORKER_COUNT", "2")
    worker = await _make_index_worker(redis, mock_status_tracker, mock_reporting)

    raw_own = json.dumps({**sample_payload, "n": 1})
    raw_live = json.dumps({**sample_payload, "n": 2})
    raw_retired = json.dumps({**sample_payload, "n": 3})
    await redis.lpush(worker.processing_queue, raw_own)
    await redis.lpush(
        f"{BaseIngestionWorker.PROCESSING_KEY_PREFIX}:stage1-worker-1", raw_live
    )
    await redis.lpush(
        f"{BaseIngestionWorker.PROCESSING_KEY_PREFIX}:stage1-worker-5", raw_retired
    )

    await worker._recover_inflight()

    # The live worker's item is untouched; the retired one is re-queued.
    assert await redis.lrange(
        f"{BaseIngestionWorker.PROCESSING_KEY_PREFIX}:stage1-worker-1", 0, -1
    ) == [raw_live]
    on_input = await redis.lrange(worker.input_queue, 0, -1)
    assert sorted(on_input) == sorted([raw_own, raw_retired])


async def test_retired_scan_stays_off_without_count_env(
    redis, mock_status_tracker, mock_reporting, sample_payload
):
    """Without a declared count env var, recovery only visits the worker's own list.

    There is no safe way to tell a retired id from a live one, so the scan
    must stay off rather than risk reclaiming in-flight work.
    """
    worker = ConcreteTestWorker(
        redis=redis,
        status_tracker=mock_status_tracker,
        reporting=mock_reporting,
        worker_id="stage1-worker-0",
    )
    assert worker.WORKER_COUNT_ENV is None

    raw_retired = json.dumps({**sample_payload, "n": 1})
    await redis.lpush(
        f"{BaseIngestionWorker.PROCESSING_KEY_PREFIX}:stage1-worker-1", raw_retired
    )

    await worker._recover_inflight()

    assert await redis.lrange(
        f"{BaseIngestionWorker.PROCESSING_KEY_PREFIX}:stage1-worker-1", 0, -1
    ) == [raw_retired]
    assert await redis.llen(worker.input_queue) == 0


# --- Review follow-ups: undriveable payloads must not cycle forever ---

def _dlq_key(worker, payload):
    """Mirror BaseIngestionWorker._send_to_dlq's per-client DLQ key."""
    request = payload.get("request")
    scope = request.get("scope") if isinstance(request, dict) else None
    client_id = (
        payload.get("client_id")
        or (scope.get("client_id") if isinstance(scope, dict) else None)
        or "_unknown"
    )
    return f"synap:ingestion:dlq:{worker.stage.value}:{client_id}"


async def test_invalid_ingestion_id_is_dead_lettered_not_requeued(
    worker, redis, sample_payload
):
    """A payload whose ingestion_id cannot parse raises before the retry
    block; requeueing it would raise the same line forever. It is
    dead-lettered with a FAILED marker and the claim is released."""
    bad = {**sample_payload, "ingestion_id": "not-a-uuid"}
    await redis.lpush(worker.input_queue, json.dumps(bad))

    worker_task = asyncio.create_task(worker.run())
    await asyncio.sleep(0.5)
    await worker.stop()
    await asyncio.sleep(0.1)
    worker_task.cancel()
    try:
        await worker_task
    except asyncio.CancelledError:
        pass

    # Not requeued, not stranded on the processing list.
    assert await redis.llen(worker.input_queue) == 0
    assert await redis.llen(worker.processing_queue) == 0

    dlq = await redis.lrange(_dlq_key(worker, bad), 0, -1)
    assert len(dlq) == 1
    entry = json.loads(dlq[0])
    assert entry["status"] == "FAILED"
    assert "invalid ingestion_id" in entry["error"]


async def test_invalid_json_is_acked_and_dead_lettered(
    worker, redis, sample_payload
):
    """Raw bytes that are not valid JSON are dead-lettered and the claim
    released, instead of staying on the processing list and coming back
    after every restart."""
    await redis.lpush(worker.input_queue, "this is not json")

    worker_task = asyncio.create_task(worker.run())
    await asyncio.sleep(0.5)
    await worker.stop()
    await asyncio.sleep(0.1)
    worker_task.cancel()
    try:
        await worker_task
    except asyncio.CancelledError:
        pass

    assert await redis.llen(worker.input_queue) == 0
    assert await redis.llen(worker.processing_queue) == 0

    dlq = await redis.lrange(
        f"synap:ingestion:dlq:{worker.stage.value}:_unknown", 0, -1
    )
    assert len(dlq) == 1
    entry = json.loads(dlq[0])
    assert entry["status"] == "FAILED"
    assert "invalid JSON" in entry["error"]
    assert entry["raw_payload"] == "this is not json"


async def test_error_path_requeue_cap_dead_letters_persistent_failures(
    worker, redis, sample_payload
):
    """An item that keeps failing outside the retry envelope is requeued at
    most MAX_REQUEUES times, then dead-lettered with a FAILED marker."""
    await redis.lpush(worker.input_queue, json.dumps(sample_payload))

    worker._enqueue_next = AsyncMock(side_effect=RuntimeError("redis down"))
    worker.MAX_REQUEUES = 1

    worker_task = asyncio.create_task(worker.run())
    # The error path sleeps 1s between passes; two passes plus the cap
    # decision need more than one window.
    await asyncio.sleep(2.5)
    await worker.stop()
    await asyncio.sleep(0.1)
    worker_task.cancel()
    try:
        await worker_task
    except asyncio.CancelledError:
        pass

    # Capped: gone from both lists, present on the DLQ with FAILED.
    assert await redis.llen(worker.input_queue) == 0
    assert await redis.llen(worker.processing_queue) == 0
    dlq = await redis.lrange(_dlq_key(worker, sample_payload), 0, -1)
    assert len(dlq) == 1
    entry = json.loads(dlq[0])
    assert entry["status"] == "FAILED"
    assert "giving up" in entry["error"]


class Stage23ShapedTestWorker(ConcreteTestWorker):
    """Mirrors Stage23Worker's recovery configuration: startup.py defaults
    this stage's fleet to 3 when its env var is unset."""

    WORKER_COUNT_ENV = "STAGE23_WORKER_COUNT"
    DEFAULT_WORKER_COUNT = 3


async def test_unset_count_env_falls_back_to_startup_default(
    redis, mock_status_tracker, mock_reporting, sample_payload, monkeypatch
):
    """With the count env var unset, recovery assumes startup.py's default
    fleet size — not 1. The old behaviour (default 1 while startup starts 3)
    made worker-0 drain live workers' processing lists."""
    monkeypatch.delenv("STAGE23_WORKER_COUNT", raising=False)
    worker = Stage23ShapedTestWorker(
        redis=redis,
        status_tracker=mock_status_tracker,
        reporting=mock_reporting,
        worker_id="stage23-worker-0",
    )

    raw_live1 = json.dumps({**sample_payload, "n": 1})
    raw_live2 = json.dumps({**sample_payload, "n": 2})
    raw_retired = json.dumps({**sample_payload, "n": 3})
    prefix = BaseIngestionWorker.PROCESSING_KEY_PREFIX
    await redis.lpush(f"{prefix}:stage23-worker-1", raw_live1)
    await redis.lpush(f"{prefix}:stage23-worker-2", raw_live2)
    await redis.lpush(f"{prefix}:stage23-worker-3", raw_retired)

    await worker._recover_inflight()

    # Workers 1 and 2 are live under the shared default (3): untouched.
    assert await redis.lrange(f"{prefix}:stage23-worker-1", 0, -1) == [raw_live1]
    assert await redis.lrange(f"{prefix}:stage23-worker-2", 0, -1) == [raw_live2]
    # Worker 3 is beyond the default fleet: drained.
    assert await redis.llen(f"{prefix}:stage23-worker-3") == 0
    assert json.loads(await redis.lpop(worker.input_queue))["n"] == 3
