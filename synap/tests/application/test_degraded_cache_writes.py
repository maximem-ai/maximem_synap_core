"""A degraded fetch must not be remembered as a complete answer.

The L1 cache holds a result for 300s. A fetch whose vector arm failed still
returns the other arms' items, and before the fix that partial bundle was
written under the request's key: the next identical request read the partial
answer back as a hit for the full TTL (issue #19). The visibility-policy and
graph-liveness faults were already excluded; the vector arm was the one leg
that read less without being on the list.
"""

import pytest

from synap.cloud.agents.models.bundles import ContextBundle, ContextItem
from synap.cloud.application.client_api.retrieval_manager import (
    RetrievalManager,
    record_retrieval_fault,
    _RETRIEVAL_FAULTS,
)


class _FakeCache:
    def __init__(self):
        self.writes = []

    async def set(self, key, value, ex=None):
        self.writes.append(key)


def _bundle_with_items():
    return ContextBundle(
        bundle_id="b",
        decision_id="d",
        retrieval_mode="accurate",
        token_budget=100,
        items_by_type={
            "facts": [
                ContextItem(
                    item_id="m1",
                    content="hello",
                    context_type="fact",
                    source="graph",
                    confidence=0.9,
                    similarity_score=0.9,
                    relevance_score=0.9,
                )
            ]
        },
    )


def _manager():
    mgr = RetrievalManager.__new__(RetrievalManager)
    mgr.cache = _FakeCache()
    return mgr


@pytest.mark.asyncio
async def test_a_failed_vector_arm_is_not_cached():
    """The vector arm failed, the graph arm answered: the bundle is partial,
    and a partial answer must not be served as a cache hit for five minutes."""
    mgr = _manager()
    token = _RETRIEVAL_FAULTS.set([])
    try:
        record_retrieval_fault(
            "vector search (scope rung 0)",
            RuntimeError("Error creating hnsw segment reader: Nothing found on disk"),
        )
        await mgr._cache_result("cache-key", _bundle_with_items())
    finally:
        _RETRIEVAL_FAULTS.reset(token)

    assert mgr.cache.writes == []


@pytest.mark.asyncio
async def test_a_clean_bundle_is_still_cached():
    """The guard exists for degraded fetches only; a healthy bundle is written."""
    mgr = _manager()
    await mgr._cache_result("cache-key", _bundle_with_items())

    assert mgr.cache.writes == ["cache-key"]


@pytest.mark.asyncio
async def test_an_informational_fault_does_not_block_the_cache():
    """The temporal filter and the Jev re-rank report without reading less;
    their responses are complete and stay cacheable."""
    mgr = _manager()
    token = _RETRIEVAL_FAULTS.set([])
    try:
        record_retrieval_fault(
            "Temporal window filter", "window matched nothing, filter discarded"
        )
        record_retrieval_fault("Jev re-rank", "returned a different item count")
        await mgr._cache_result("cache-key", _bundle_with_items())
    finally:
        _RETRIEVAL_FAULTS.reset(token)

    assert mgr.cache.writes == ["cache-key"]
