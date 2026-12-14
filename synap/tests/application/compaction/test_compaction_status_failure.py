"""The status endpoint reports the latest attempt, even with an older summary."""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from synap.cloud.application.compaction.storage import CompactionStorage, _epoch_microseconds
from synap.cloud.application.sdk_api import sdk_compaction, sdk_context
from synap.cloud.shared.conversation_id_norm import coerce_conversation_id


NOW = datetime.now(timezone.utc)
CID = "support-chat-42"


def _compacted(created_at=NOW):
    return SimpleNamespace(
        metadata=SimpleNamespace(
            created_at=created_at,
            compaction_id="compact-1",
            compression_ratio=0.5,
            version=1,
        ),
        quality_assurance=SimpleNamespace(validation_score=0.9),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "running,latest,failed_at,expected",
    [
        (True, _compacted(), NOW + timedelta(minutes=1), "in_progress"),
        (False, _compacted(), NOW + timedelta(minutes=1), "failed"),
        (False, _compacted(), NOW - timedelta(minutes=1), "completed"),
        (False, None, NOW, "failed"),
        (False, None, None, "not_started"),
    ],
)
async def test_status_uses_latest_attempt(monkeypatch, running, latest, failed_at, expected):
    monkeypatch.setattr(sdk_compaction, "_verify_conversation_ownership", AsyncMock(return_value=True))
    storage = SimpleNamespace(
        is_compaction_in_progress=AsyncMock(return_value=running),
        get_latest=AsyncMock(return_value=latest),
        get_compaction_failure=AsyncMock(return_value=(
            {"failed_at": failed_at.isoformat(), "error_message": "model crashed"}
            if failed_at else None
        )),
    )
    monkeypatch.setattr(sdk_compaction, "_storage", storage)

    response = await sdk_compaction.get_compaction_status(
        CID, auth=SimpleNamespace(instance_id="instance-1"), session=object()
    )

    assert response.status == expected
    if expected == "failed":
        assert response.error_message == "model crashed"
        if latest:
            assert response.latest_version == 1
            assert response.latest_created_at == latest.metadata.created_at
    if running:
        storage.get_latest.assert_not_awaited()


class FakeRedis:
    def __init__(self):
        self.values = {}

    async def setex(self, key, ttl, value):
        assert ttl == 3600
        self.values[key] = value

    async def get(self, key):
        return self.values.get(key)

    async def delete(self, key):
        self.values.pop(key, None)

    async def eval(self, script, key_count, key, succeeded_at_us):
        assert key_count == 1 and "redis.call('DEL', KEYS[1])" in script
        marker = json.loads(self.values[key]) if key in self.values else None
        if marker and marker.get("failed_at_epoch_us", float("inf")) <= int(succeeded_at_us):
            await self.delete(key)


@pytest.mark.asyncio
async def test_failure_marker_uses_the_same_key_for_non_uuid_ids():
    storage = CompactionStorage()
    storage._redis = FakeRedis()

    await storage.set_compaction_failed(CID, "model crashed")

    key = f"compaction_failed:{coerce_conversation_id(CID)}"
    assert list(storage._redis.values) == [key]
    assert json.loads(storage._redis.values[key])["error_message"] == "model crashed"
    assert (await storage.get_compaction_failure(CID))["error_message"] == "model crashed"
    assert await storage.get_compaction_failure(coerce_conversation_id(CID)) is not None


@pytest.mark.asyncio
async def test_failure_then_success_reports_completed(monkeypatch):
    storage = CompactionStorage()
    storage._redis = FakeRedis()

    await storage.set_compaction_failed(CID, "model crashed")
    assert await storage.get_compaction_failure(CID) is not None
    failure = await storage.get_compaction_failure(CID)
    await storage.clear_compaction_failed(
        CID, datetime.fromisoformat(failure["failed_at"]) + timedelta(seconds=1)
    )
    assert await storage.get_compaction_failure(CID) is None

    monkeypatch.setattr(sdk_compaction, "_verify_conversation_ownership", AsyncMock(return_value=True))
    storage.is_compaction_in_progress = AsyncMock(return_value=False)
    storage.get_latest = AsyncMock(return_value=_compacted())
    monkeypatch.setattr(sdk_compaction, "_storage", storage)

    response = await sdk_compaction.get_compaction_status(
        CID, auth=SimpleNamespace(instance_id="instance-1"), session=object()
    )
    assert response.status == "completed"


@pytest.mark.asyncio
async def test_summary_reads_manual_failure_for_non_uuid_id():
    storage = CompactionStorage()
    storage._redis = FakeRedis()

    await storage.set_compaction_failed(CID, "model crashed")

    assert await sdk_context._has_compaction_failed_marker(storage._redis, CID)
    failure = await storage.get_compaction_failure(CID)
    await storage.clear_compaction_failed(
        CID, datetime.fromisoformat(failure["failed_at"]) + timedelta(seconds=1)
    )
    assert not await sdk_context._has_compaction_failed_marker(storage._redis, CID)


@pytest.mark.asyncio
async def test_older_success_cannot_clear_newer_failure(monkeypatch):
    storage = CompactionStorage()
    storage._redis = FakeRedis()
    old_success = datetime.now(timezone.utc) - timedelta(minutes=1)

    await storage.set_compaction_failed(CID, "newer attempt failed")
    failure = await storage.get_compaction_failure(CID)
    assert failure["failed_at_epoch_us"] > _epoch_microseconds(old_success)

    await storage.clear_compaction_failed(CID, old_success)

    assert (await storage.get_compaction_failure(CID))["error_message"] == "newer attempt failed"
    storage.is_compaction_in_progress = AsyncMock(return_value=False)
    storage.get_latest = AsyncMock(return_value=_compacted(old_success))
    monkeypatch.setattr(sdk_compaction, "_storage", storage)
    monkeypatch.setattr(sdk_compaction, "_verify_conversation_ownership", AsyncMock(return_value=True))
    response = await sdk_compaction.get_compaction_status(
        CID, auth=SimpleNamespace(instance_id="instance-1"), session=object()
    )
    assert response.status == "failed"
