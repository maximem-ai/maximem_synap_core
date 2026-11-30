"""Invalid model output must fail ingestion instead of looking like an empty extraction."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from synap.cloud.agents.ingestion.models import Stage2Output
from synap.cloud.agents.ingestion.models.enums import MemoryType
from synap.cloud.agents.ingestion.pipeline.stage3_extraction import Stage3Extractor
from synap.cloud.memory_config.config_schema import ConfigMetadata, MemoryArchitectureConfig


class FixedLLM:
    def __init__(self, reply):
        self.reply = reply

    async def complete(self, **kwargs):
        return self.reply


async def extract(reply, monkeypatch):
    monkeypatch.setenv("STAGE3_EXTRACTION_MODE", "hybrid")
    monkeypatch.setenv("ENABLE_GRAPH_EXTRACTION", "false")
    config = MemoryArchitectureConfig(metadata=ConfigMetadata(
        client_id="c", instance_id="i", config_version="1.0.0",
        generated_at=datetime.now(timezone.utc), generated_by="test",
    ))
    extractor = Stage3Extractor(config=config, llm_client=FixedLLM(reply))
    return await extractor.extract(
        content="User: I prefer dark mode.",
        stage2_output=Stage2Output(
            input_id="t", categories=[], extraction_priorities=[MemoryType.FACTS],
        ),
        document_id="d",
        request_scope=SimpleNamespace(instance_id="i", user_id="u", customer_id=None),
    )


@pytest.mark.parametrize("invalid_reply", [
    '{"extracted": [{"content": "The user prefers dark mode"}',
    '{"extracted": "not a list"}',
    '{"extracted": [{"type": "facts"}]}',
    '{"extracted": [{"content": "The user prefers dark mode"}]}',
    '{"extracted": [{"type": "unknown", "content": "The user prefers dark mode"}]}',
])
@pytest.mark.asyncio
async def test_invalid_extraction_reply_fails_instead_of_returning_no_memories(invalid_reply, monkeypatch):
    with pytest.raises(ValueError, match="Invalid LLM extraction response"):
        await extract(invalid_reply, monkeypatch)


@pytest.mark.asyncio
async def test_valid_empty_extraction_can_complete(monkeypatch):
    output = await extract('{"extracted": []}', monkeypatch)
    assert output.memories == []


@pytest.mark.asyncio
async def test_unrequested_known_type_is_still_ignored(monkeypatch):
    output = await extract(
        '{"extracted": [{"type": "preferences", "content": "The user prefers dark mode"}]}',
        monkeypatch,
    )
    assert output.memories == []


@pytest.mark.parametrize("invalid_reply", [
    '{"extracted": [{"content": "cut off"}',
    "CONFIDENCE: 0.9",
    "MEMORY:",
])
def test_baseline_parser_distinguishes_invalid_reply_from_valid_empty_list(invalid_reply):
    extractor = Stage3Extractor(config=None, llm_client=FixedLLM(""))
    with pytest.raises(ValueError, match="Invalid LLM extraction response"):
        extractor._parse_extraction(invalid_reply, MemoryType.FACTS)
    assert extractor._parse_extraction("[]", MemoryType.FACTS) == []


def test_baseline_parser_preserves_legacy_memory():
    extractor = Stage3Extractor(config=None, llm_client=FixedLLM(""))
    parsed = extractor._parse_extraction("MEMORY: The user prefers dark mode.\nCONFIDENCE: 0.9", MemoryType.FACTS)
    assert parsed[0]["content"] == "The user prefers dark mode."


@pytest.mark.parametrize("finish_reason", ["length", "max_tokens"])
@pytest.mark.asyncio
async def test_truncated_json_completion_fails_before_parsing(finish_reason, monkeypatch):
    from synap.cloud.application.ingestion import startup
    from synap.cloud.infrastructure import llm

    class Manager:
        async def complete(self, **kwargs):
            return SimpleNamespace(content="[]", finish_reason=finish_reason)

    monkeypatch.setattr(llm, "get_llm_manager", lambda: Manager())
    client = startup._get_llm_client()
    with pytest.raises(ValueError, match="LLM response truncated"):
        await client.complete(messages=[{"role": "user", "content": "test"}], json_mode=True)
