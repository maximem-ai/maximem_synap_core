"""A degraded fetch must not be remembered as a complete answer.

The L1 cache holds a result for 300s. A fetch whose vector arm failed still
returns the other arms' items, and before the fix that partial bundle was
written under the request's key: the next identical request read the partial
answer back as a hit for the full TTL (issue #19). The visibility-policy and
graph-liveness faults were already excluded; the vector arm was the one leg
that read less without being on the list.
"""

import numpy as np
import pytest

from synap.cloud.agents.models.bundles import ContextBundle, ContextItem
from synap.cloud.application.client_api import retrieval_manager
from synap.cloud.application.client_api.retrieval_manager import (
    RetrievalManager,
    record_retrieval_fault,
    _RETRIEVAL_FAULTS,
    _VECTOR_SEARCH_FAULT,
)
from synap.cloud.shared.scope import ScopeHierarchy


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


class _RaisingVectorStore:
    """A vector store whose batch_search fails on every call."""

    async def batch_search(self, **kwargs):
        raise RuntimeError("chroma is down")

    async def search(self, **kwargs):
        raise RuntimeError("chroma is down")


@pytest.mark.asyncio
async def test_a_raising_batch_search_is_not_cached():
    """Drive _direct_similarity_search with a vector store whose
    batch_search raises: every vector arm read less, the fault must be
    recorded under the shared prefix, and the resulting bundle must not
    reach the cache."""
    mgr = RetrievalManager.__new__(RetrievalManager)
    mgr.cache = _FakeCache()
    mgr.vector = _RaisingVectorStore()
    scope = ScopeHierarchy(instance_id="inst-1", client_id="cli-1", user_id="user-1")
    queries = ["user preferences"]
    vectors = [np.array([0.1] * 8, dtype=np.float32)]

    token = _RETRIEVAL_FAULTS.set([])
    try:
        items = await mgr._direct_similarity_search(
            scope, queries, vectors, ["facts"], top_k=5
        )
        assert items == []
        faults = _RETRIEVAL_FAULTS.get()
        assert any(f.startswith(_VECTOR_SEARCH_FAULT) for f in faults), faults

        await mgr._cache_result("cache-key", _bundle_with_items())
    finally:
        _RETRIEVAL_FAULTS.reset(token)

    assert mgr.cache.writes == []


class _FlakyVectorStore:
    """A vector store whose answers are scripted call by call."""

    def __init__(self, script):
        self._script = list(script)
        self.calls = 0

    async def batch_search(self, **kwargs):
        self.calls += 1
        answer = (
            self._script.pop(0) if self._script else self._script_default
        )
        if isinstance(answer, BaseException):
            raise answer
        return answer

    _script_default = [[]]

    async def search(self, **kwargs):
        raise RuntimeError("chroma is down")


@pytest.mark.asyncio
async def test_a_scope_chain_failure_is_not_cached(monkeypatch):
    """A scope-chain blow-up (not a per-rung result) reads less: the fault
    must be recorded under the shared prefix and the partial bundle must
    not reach the cache. The store returns a non-iterable answer, which
    crashes the per-rung loop inside the scope-chain guard."""
    store = _FlakyVectorStore(script=[123, [[]]])
    mgr = RetrievalManager.__new__(RetrievalManager)
    mgr.cache = _FakeCache()
    mgr.vector = store
    scope = ScopeHierarchy(instance_id="inst-1", client_id="cli-1", user_id="user-1")
    queries = ["user preferences"]
    vectors = [np.array([0.1] * 8, dtype=np.float32)]

    token = _RETRIEVAL_FAULTS.set([])
    try:
        items = await mgr._direct_similarity_search(
            scope, queries, vectors, ["facts"], top_k=5
        )
        assert items == []
        faults = _RETRIEVAL_FAULTS.get()
        assert any(
            f.startswith(f"{_VECTOR_SEARCH_FAULT} (scope chain)") for f in faults
        ), faults

        await mgr._cache_result("cache-key", _bundle_with_items())
    finally:
        _RETRIEVAL_FAULTS.reset(token)

    assert mgr.cache.writes == []


@pytest.mark.asyncio
async def test_a_sub_task_failure_is_not_cached(monkeypatch):
    """One embedding's search failing while the others answer reads less:
    the sub-task fault must be recorded and the partial bundle must not
    reach the cache."""
    monkeypatch.setattr(
        retrieval_manager, "_USE_PYTHON_POST_FILTER", False
    )
    store = _FlakyVectorStore(script=[[RuntimeError("embedding failed")]])
    mgr = RetrievalManager.__new__(RetrievalManager)
    mgr.cache = _FakeCache()
    mgr.vector = store
    scope = ScopeHierarchy(instance_id="inst-1", client_id="cli-1", user_id="user-1")
    queries = ["user preferences"]
    vectors = [np.array([0.1] * 8, dtype=np.float32)]

    token = _RETRIEVAL_FAULTS.set([])
    try:
        items = await mgr._direct_similarity_search(
            scope, queries, vectors, ["facts"], top_k=5
        )
        assert items == []
        faults = _RETRIEVAL_FAULTS.get()
        assert any(
            f.startswith(f"{_VECTOR_SEARCH_FAULT} (sub-task)") for f in faults
        ), faults

        await mgr._cache_result("cache-key", _bundle_with_items())
    finally:
        _RETRIEVAL_FAULTS.reset(token)

    assert mgr.cache.writes == []


@pytest.mark.asyncio
async def test_an_embedding_failure_is_not_cached(monkeypatch):
    """An embedding failure inside the outer guard returns an empty result
    with nothing recorded before the fix, so the empty bundle was cached.
    The fault must be recorded and nothing must reach the cache."""

    async def _embedding_down(self, query):
        raise RuntimeError("embedding provider is down")

    monkeypatch.setattr(
        RetrievalManager, "_get_embedding", _embedding_down
    )
    store = _FlakyVectorStore(script=[])
    mgr = RetrievalManager.__new__(RetrievalManager)
    mgr.cache = _FakeCache()
    mgr.vector = store
    scope = ScopeHierarchy(instance_id="inst-1", client_id="cli-1", user_id="user-1")
    # Two queries, one precomputed vector: the second query must be
    # embedded, and that is the call that fails.
    queries = ["user preferences", "work notes"]
    vectors = [np.array([0.1] * 8, dtype=np.float32)]

    token = _RETRIEVAL_FAULTS.set([])
    try:
        items = await mgr._direct_similarity_search(
            scope, queries, vectors, ["facts"], top_k=5
        )
        assert items == []
        faults = _RETRIEVAL_FAULTS.get()
        assert any(
            f.startswith(f"{_VECTOR_SEARCH_FAULT} (direct search)") for f in faults
        ), faults

        await mgr._cache_result("cache-key", _bundle_with_items())
    finally:
        _RETRIEVAL_FAULTS.reset(token)

    assert mgr.cache.writes == []
