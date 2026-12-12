"""Issue #8: a failed ingestion must not block the same text for 7 days.

The first send stores its response, `queued`, under the request id and under
the content hash. Nothing updated that entry when the ingestion later failed,
so every resend of the same text got the dead ingestion id back as `queued`
and nothing was processed. These tests mark an ingestion failed through the
real StatusTracker and send the text again.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock
from uuid import uuid4

import fakeredis.aioredis
import pytest

from synap.cloud.agents.ingestion.models import (
    IngestDocumentRequest,
    IngestResponse,
    IngestStatus,
    Scope,
)
from synap.cloud.agents.ingestion.pipeline.stage0_preprocessor import Stage0Preprocessor
from synap.cloud.application.ingestion import (
    IdempotencyChecker,
    IngestionManager,
    IngestionQueue,
    RateLimiter,
    RequestValidator,
    StatusTracker,
)
from synap.cloud.application.ingestion.idempotency import normalized_content_hash

TEXT = "The user lives in Lisbon and works at the harbour office."
BIG = "\n\n".join(f"Paragraph {i}. " + "The customer prefers email over phone. " * 20 for i in range(12))


class _Storage:
    persist_original = AsyncMock()
    persist_short_term = AsyncMock()
    get_short_term_by_session = AsyncMock(return_value=[])


@pytest.fixture
async def redis():
    return fakeredis.aioredis.FakeRedis()


@pytest.fixture
def status(redis):
    return StatusTracker(redis)


@pytest.fixture
def manager(redis, status):
    return IngestionManager(
        queue=IngestionQueue(redis),
        idempotency=IdempotencyChecker(redis),
        rate_limiter=RateLimiter(redis, requests_per_minute=100, requests_per_day=1000),
        status_tracker=status,
        validator=RequestValidator(max_content_size_mb=1),
        storage_provider=_Storage(),
    )


@pytest.fixture
def scope():
    return Scope(client_id=uuid4(), instance_id=uuid4(), customer_id=uuid4(), user_id=uuid4())


def _split_manager(redis, status):
    manager = IngestionManager(
        queue=IngestionQueue(redis), idempotency=IdempotencyChecker(redis),
        rate_limiter=RateLimiter(redis, requests_per_minute=100, requests_per_day=1000),
        status_tracker=status, validator=RequestValidator(max_content_size_mb=1),
        storage_provider=_Storage(),
    )
    manager._preprocessor = Stage0Preprocessor(max_tokens=200)
    return manager


def _send(scope, content=TEXT, request_id=None):
    return IngestDocumentRequest(content=content, scope=scope,
                                 **({"request_id": request_id} if request_id else {}))


async def _fail(status, ingestion_id, stage="stage_3_extraction"):
    """Fail an ingestion the way a worker does: with the stage it failed in."""
    await status.update(ingestion_id, IngestStatus.FAILED, error_stage=stage,
                        error_message="All models failed: model 'llama-missing' not found")


class TestAResendAfterAFailure:

    @pytest.mark.asyncio
    async def test_is_ingested_again_under_a_new_id(self, manager, status, scope):
        first = await manager.ingest_document(_send(scope))
        await _fail(status, first.ingestion_id)

        again = await manager.ingest_document(_send(scope))

        assert again.ingestion_id != first.ingestion_id
        assert again.status == IngestStatus.QUEUED
        assert (await status.get(again.ingestion_id)).status == IngestStatus.QUEUED

    @pytest.mark.asyncio
    async def test_then_dedupes_against_the_new_ingestion(self, manager, status, scope):
        first = await manager.ingest_document(_send(scope))
        await _fail(status, first.ingestion_id)
        again = await manager.ingest_document(_send(scope))

        third = await manager.ingest_document(_send(scope))

        assert third.ingestion_id == again.ingestion_id

    @pytest.mark.asyncio
    async def test_with_the_same_request_id_is_ingested_again(self, manager, status, scope):
        first = await manager.ingest_document(_send(scope, request_id="req-1"))
        await _fail(status, first.ingestion_id)

        again = await manager.ingest_document(_send(scope, request_id="req-1"))

        assert again.ingestion_id != first.ingestion_id

    @pytest.mark.asyncio
    async def test_of_a_split_document_whose_chunks_failed_is_ingested_again(self, redis, status, scope):
        manager = _split_manager(redis, status)
        first = await manager.ingest_document(_send(scope, content=BIG))
        children = json.loads(await redis.get(f"ingestion:children:{first.ingestion_id}"))
        assert len(children) > 1
        for child in children:
            await _fail(status, child)
        assert (await status.get(first.ingestion_id)).status == IngestStatus.FAILED

        again = await manager.ingest_document(_send(scope, content=BIG))

        assert again.ingestion_id != first.ingestion_id
        new_children = json.loads(await redis.get(f"ingestion:children:{again.ingestion_id}"))
        assert not set(new_children) & set(children)


class TestTheDedupeStillHolds:

    @pytest.mark.asyncio
    async def test_after_a_failure_in_stage_4(self, manager, status, scope):
        # Stage 4 writes the memory rows before its knowledge-update step, so a
        # failure there can leave memories behind. A new ingestion would store
        # them twice; replay re-runs these under the same ingestion id.
        first = await manager.ingest_document(_send(scope))
        await _fail(status, first.ingestion_id, stage="stage_4_organization")

        again = await manager.ingest_document(_send(scope))

        assert again.ingestion_id == first.ingestion_id
        assert again.status == IngestStatus.FAILED
        assert again.error_stage == "stage_4_organization"

    @pytest.mark.asyncio
    async def test_when_the_status_is_gone(self, manager, redis, scope):
        # With no status there is no way to tell whether anything was stored.
        first = await manager.ingest_document(_send(scope))
        await redis.delete(f"ingestion:status:{first.ingestion_id}")

        again = await manager.ingest_document(_send(scope))

        assert again.ingestion_id == first.ingestion_id

    @pytest.mark.asyncio
    async def test_for_a_split_document_with_a_chunk_that_failed_in_stage_4(self, redis, status, scope):
        manager = _split_manager(redis, status)
        first = await manager.ingest_document(_send(scope, content=BIG))
        children = json.loads(await redis.get(f"ingestion:children:{first.ingestion_id}"))
        for i, child in enumerate(children):
            await _fail(status, child, stage="stage_4_organization" if i == 0 else "stage_3_extraction")

        again = await manager.ingest_document(_send(scope, content=BIG))

        assert again.ingestion_id == first.ingestion_id

    @pytest.mark.asyncio
    async def test_for_a_resent_batch_and_counts_no_failures(self, manager, status, scope):
        from synap.cloud.agents.ingestion.models import IngestBatchRequest

        docs = [_send(scope, content=f"Note {i}. " + TEXT) for i in range(2)]
        first = await manager.ingest_batch(IngestBatchRequest(documents=docs, scope=scope))
        for result in first.document_results:
            await status.update(result.ingestion_id, IngestStatus.COMPLETED, memories_created=1)

        again = await manager.ingest_batch(IngestBatchRequest(
            documents=[_send(scope, content=d.content) for d in docs], scope=scope))

        assert (again.succeeded, again.failed) == (2, 0)
        assert again.status == IngestStatus.QUEUED

    @pytest.mark.asyncio
    async def test_for_a_resent_batch_and_still_counts_a_partly_failed_document(self, redis, status, scope):
        from synap.cloud.agents.ingestion.models import IngestBatchRequest

        manager = _split_manager(redis, status)
        first = await manager.ingest_batch(IngestBatchRequest(
            documents=[_send(scope, content=BIG)], scope=scope))
        parent = first.document_results[0].ingestion_id
        children = json.loads(await redis.get(f"ingestion:children:{parent}"))
        await status.update(children[0], IngestStatus.COMPLETED, memories_created=1)
        for child in children[1:]:
            await _fail(status, child, stage="stage_4_organization")

        again = await manager.ingest_batch(IngestBatchRequest(
            documents=[_send(scope, content=BIG)], scope=scope))

        assert again.document_results[0].status == IngestStatus.PARTIAL_SUCCESS
        assert (again.succeeded, again.failed) == (0, 1)
        assert again.status == IngestStatus.PARTIAL_SUCCESS

    @pytest.mark.asyncio
    async def test_for_a_completed_ingestion_and_reports_its_current_status(self, manager, status, scope):
        first = await manager.ingest_document(_send(scope))
        await status.update(first.ingestion_id, IngestStatus.COMPLETED,
                            completed_at=datetime.now(timezone.utc), memories_created=2)

        again = await manager.ingest_document(_send(scope))

        assert again.ingestion_id == first.ingestion_id
        assert again.status == IngestStatus.COMPLETED
        assert again.memories_created == 2

    @pytest.mark.asyncio
    async def test_for_an_ingestion_in_flight(self, manager, status, scope):
        first = await manager.ingest_document(_send(scope))
        await status.update(first.ingestion_id, IngestStatus.PROCESSING)

        again = await manager.ingest_document(_send(scope))

        assert again.ingestion_id == first.ingestion_id
        assert again.status == IngestStatus.PROCESSING


class TestReleaseFailed:
    """`release_failed` drops entries only for an ingestion that failed before storage."""

    def _response(self, ingestion_id, status=IngestStatus.QUEUED, stage=None):
        return IngestResponse(request_id="req", ingestion_id=ingestion_id, status=status,
                              document_id="doc", queued_at=datetime.now(timezone.utc),
                              error_stage=stage)

    async def _setup(self, redis, scope, status_value, stage):
        checker, tracker, failed = IdempotencyChecker(redis), StatusTracker(redis), uuid4()
        content_hash = normalized_content_hash(TEXT)
        await tracker.create(failed, self._response(failed))
        await tracker.update(failed, status_value, error_stage=stage)
        await checker.store("req", self._response(failed), content_hash=content_hash, scope=scope)
        return checker, tracker, failed, content_hash

    @pytest.mark.asyncio
    async def test_drops_the_entries_of_an_ingestion_that_failed_before_storage(self, redis, scope):
        checker, tracker, failed, content_hash = await self._setup(
            redis, scope, IngestStatus.FAILED, "stage_3_extraction")

        assert await checker.release_failed(failed, "req", content_hash, scope,
                                            await tracker.status_keys(failed))
        assert await checker.check("req", content_hash, scope) is None

    @pytest.mark.asyncio
    async def test_keeps_them_once_a_replay_has_queued_it_again(self, redis, scope):
        checker, tracker, failed, content_hash = await self._setup(
            redis, scope, IngestStatus.QUEUED, None)

        assert not await checker.release_failed(failed, "req", content_hash, scope,
                                                await tracker.status_keys(failed))
        assert await checker.owner_of(content_hash, scope) == failed

    @pytest.mark.asyncio
    async def test_leaves_an_entry_a_newer_ingestion_owns(self, redis, scope):
        checker, tracker, failed, content_hash = await self._setup(
            redis, scope, IngestStatus.FAILED, "stage_3_extraction")
        newer = uuid4()
        await checker.store("req-2", self._response(newer), content_hash=content_hash, scope=scope)

        assert not await checker.release_failed(failed, "req-2", content_hash, scope,
                                                await tracker.status_keys(failed))
        assert await checker.owner_of(content_hash, scope) == newer


class TestReplay:
    """A dead letter whose text was sent again must not run a second time."""

    async def _dead_letter(self, redis, scope, ingestion_id):
        request = _send(scope)
        item = {"ingestion_id": str(ingestion_id), "request": request.model_dump(mode="json"),
                "error": "connection refused", "failed_at": "2026-12-12T00:00:00+00:00"}
        key = f"synap:ingestion:dlq:stage_4_organization:{scope.client_id}"
        await redis.lpush(key, json.dumps(item))
        return key

    @pytest.mark.asyncio
    async def test_skips_a_dead_letter_whose_text_a_newer_ingestion_holds(self, redis, scope):
        from synap.cloud.agents.ingestion import replay

        dead, newer = uuid4(), uuid4()
        key = await self._dead_letter(redis, scope, dead)
        await IdempotencyChecker(redis).store(
            "req-new", TestReleaseFailed()._response(newer),
            content_hash=normalized_content_hash(TEXT), scope=scope)

        counts = await replay.replay(redis, commit=True)

        assert counts["replayed"] == 0
        assert counts["skipped_superseded"] == 1
        assert await redis.llen("synap:ingestion:stage4") == 0
        assert await redis.llen(key) == 1  # left for a person to clear, like other skips

    @pytest.mark.asyncio
    async def test_still_replays_a_dead_letter_nobody_resent(self, redis, scope):
        from synap.cloud.agents.ingestion import replay

        dead = uuid4()
        await self._dead_letter(redis, scope, dead)
        await IdempotencyChecker(redis).store(
            "req-old", TestReleaseFailed()._response(dead),
            content_hash=normalized_content_hash(TEXT), scope=scope)

        counts = await replay.replay(redis, commit=True)

        assert counts["replayed"] == 1
        assert await redis.llen("synap:ingestion:stage4") == 1

    @pytest.mark.asyncio
    async def test_marks_the_ingestion_queued_so_a_later_resend_dedupes_to_it(
        self, manager, redis, status, scope,
    ):
        from synap.cloud.agents.ingestion import replay

        first = await manager.ingest_document(_send(scope))
        await _fail(status, first.ingestion_id)
        await self._dead_letter(redis, scope, first.ingestion_id)

        assert (await replay.replay(redis, commit=True))["replayed"] == 1
        assert (await status.get(first.ingestion_id)).status == IngestStatus.QUEUED

        again = await manager.ingest_document(_send(scope))

        assert again.ingestion_id == first.ingestion_id
