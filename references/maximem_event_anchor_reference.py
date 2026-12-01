"""Reference implementation: event-anchored memories with four dimensions.

Standalone, dependency-free (stdlib only). Extends the `environment` axis
reference (issue #74) with:

1. EVENT ANCHORING -- memories are anchored to the event they describe
   (`event_id` + `content_anchor`), not to who said it. The ledger follows
   the event, not the deployment, the user, or the session.

2. FOUR DIMENSIONS -- time (`temporal_category`, existing), space
   (`environment`, #74), causality (`caused_by`, new: forward references to
   the events this one was caused by; effects are derived by reverse index,
   never double-written), attributes (`entities`, existing).

3. GATE -- two rules:
   Rule 1 (#74): supersede only within the same environment scope.
   Rule 2 (new): records on a causal chain never supersede each other --
   causes and effects are append-only. The cost of a wrong supersede is
   asymmetric: erasing a cause breaks the whole chain's explanation, while
   missing an effect can be added later. Default strict, fail-closed: a
   caller who omits the causal index cannot retire an event-aware row at
   all -- the refusal is logged, never silent. Legacy rows (no event_id)
   keep the #74 behavior when no index is supplied, and are still checked
   against the reverse index when one is.

4. READ -- query by any dimension combination, including causality; every
   row is labeled per dimension, never silently merged. A cause-root query
   walks `caused_by` recursively and labels each row with its chain depth;
   every live saying of an event on the chain is returned at that event's
   depth.

Scope note: `content_anchor` is carried and labeled, but this reference
does NOT implement anchor resolution (deciding whether two sayings
describe the same event). That judgment belongs to the classifier, the
same way SUPERSEDE/ENRICH does; the field only gives it a place to land.

Compatibility: all new fields are optional. Rows without them behave
exactly like the #74 reference (an old row is treated as a single event
keyed by its memory_id).

Run:  python3 maximem_event_anchor_reference.py
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger("synap.event_anchor")

KNOWN_ENVIRONMENTS = ("production", "staging", "development", "local")


def normalize_environment(value: object) -> Optional[str]:
    """Same validator-style normalization as the #74 reference: never
    raises, logs and falls back so a prompt regression shows up as a rate,
    not a dead-lettered document."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("", "none", "null", "*", "any", "all"):
        return None
    if text not in KNOWN_ENVIRONMENTS:
        logger.warning("extraction_environment_unknown value=%r kept as-is",
                       str(value)[:60])
    return text


def normalize_event_id(value: object) -> Optional[str]:
    """Same spirit: never raises. Empty spellings collapse to None."""
    if value is None:
        return None
    text = str(value).strip()
    if text in ("", "none", "null"):
        return None
    return text


@dataclass
class EventMemory:
    """A memory row anchored to an event. Fields aligned with
    ExtractedMemory; only the new axes are shown in full."""
    memory_id: str
    content: str
    # -- event anchor --
    event_id: Optional[str] = None          # None = legacy row (single event)
    content_anchor: Optional[str] = None    # normalized event description / fingerprint
    # -- four dimensions --
    temporal_category: str = "perpetual"    # time (existing)
    environment: Optional[str] = None       # space (#74, None = wildcard)
    caused_by: Tuple[str, ...] = ()         # causality: forward refs to causes (new)
    entities: Tuple[str, ...] = ()          # attributes (existing)
    superseded_by: Optional[str] = None

    def __post_init__(self) -> None:
        self.environment = normalize_environment(self.environment)
        self.event_id = normalize_event_id(self.event_id)
        self.caused_by = tuple(
            e for e in (normalize_event_id(c) for c in self.caused_by) if e
        )

    @property
    def scope_label(self) -> str:
        return self.environment if self.environment else "wildcard"


def build_causal_index(memories: List[EventMemory]) -> Dict[str, Set[str]]:
    """event_id -> set of its direct causes, from LIVE rows only.

    A superseded row's `caused_by` is history: a corrected saying that
    dropped a mistaken cause must not keep that link alive in the index,
    or the gate would go on protecting a cause nothing live refers to.
    Legacy rows (event_id=None) are their own event keyed by memory_id,
    so old data keeps working."""
    index: Dict[str, Set[str]] = {}
    for m in memories:
        if m.superseded_by is not None:
            continue
        key = m.event_id or m.memory_id
        index.setdefault(key, set()).update(m.caused_by)
    return index


def cause_chain(memories: List[EventMemory],
                root_event: str) -> List[Tuple[EventMemory, int]]:
    """Walk `caused_by` recursively from `root_event`; return
    (row, chain_depth) pairs. Depth 0 = the root event itself.

    Every LIVE row of an event on the chain is returned at that event's
    depth -- a superseded saying never hides its live replacement, and
    multiple live sayings of one event all survive."""
    index = build_causal_index(memories)
    live_by_event: Dict[str, List[EventMemory]] = {}
    for m in memories:
        if m.superseded_by is None:
            live_by_event.setdefault(m.event_id or m.memory_id, []).append(m)
    out: List[Tuple[EventMemory, int]] = []
    seen: Set[str] = set()
    queue = deque([(root_event, 0)])
    while queue:
        event, depth = queue.popleft()
        if event in seen:
            continue
        seen.add(event)
        for row in live_by_event.get(event, ()):
            out.append((row, depth))
        for cause in sorted(index.get(event, ())):
            if cause not in seen:
                queue.append((cause, depth + 1))
    return out


# ---------------------------------------------------------------------------
# The gate. Two rules, both cheap checks beside the existing direction guard.
# ---------------------------------------------------------------------------

def can_supersede(new: EventMemory, old: EventMemory,
                  causal_index: Optional[Dict[str, Set[str]]] = None) -> bool:
    """May `new` retire `old`?

    Rule 1 (#74): same-environment scope only. None counts as its own
    scope; cross-environment falls through to ENRICH/UNRELATED.

    Rule 2 (new): a record that other live records depend on as a cause is
    append-only -- it can never be retired, only enriched. Asymmetric cost:
    erasing a cause breaks the whole chain's explanation, while adding a
    missing effect (or a corrected wording as a new row) is cheap. The
    check uses the reverse index: if any live row lists the old row's
    event key (`event_id`, or `memory_id` for a legacy row) in its
    `caused_by`, the answer is no.

    Fail-closed: if `causal_index` is omitted, rule 2 cannot be evaluated,
    so an event-aware row can never be retired on such a call -- the
    refusal is logged so it never happens silently. A legacy row (no
    event_id) keeps the #74 behavior on an index-less call.
    """
    if old.environment != new.environment:
        return False
    old_key = old.event_id or old.memory_id
    if causal_index is None:
        if old.event_id is not None:
            logger.warning(
                "can_supersede_causal_index_missing old_event=%r -- "
                "refusing: rule 2 cannot be evaluated, pass "
                "build_causal_index() output", old.event_id)
            return False
        return True
    for causes in causal_index.values():
        if old_key in causes:
            return False
    return True


# ---------------------------------------------------------------------------
# Read semantics: query by dimensions, label per dimension, never merge.
# ---------------------------------------------------------------------------

def query(memories: List[EventMemory],
          environment: Optional[str] = None,
          temporal_category: Optional[str] = None,
          entity: Optional[str] = None,
          caused_by: Optional[str] = None
          ) -> List[Tuple[EventMemory, Dict[str, str]]]:
    """Return (row, dimension_labels) pairs.

    Each provided dimension filters; every returned row carries a label per
    dimension (its effective value), so the caller can prefer the specific
    one. Unprovided dimensions return everything, labeled -- staging and
    production stay two sayings, cause and effect stay two rows. The
    `caused_by` filter selects direct effects: rows whose `caused_by` lists
    the given event. Superseded rows are hidden, exactly like retrieval
    hides superseded rows today.
    """
    wanted_env = normalize_environment(environment)
    out = []
    for m in memories:
        if m.superseded_by is not None:
            continue
        if wanted_env is not None and m.environment not in (None, wanted_env):
            continue
        if temporal_category is not None and m.temporal_category != temporal_category:
            continue
        if entity is not None and entity not in m.entities:
            continue
        if caused_by is not None and caused_by not in m.caused_by:
            continue
        out.append((m, {
            "time": m.temporal_category,
            "space": m.scope_label,
            "causality": ",".join(m.caused_by) if m.caused_by else "root",
            "attributes": ",".join(m.entities) if m.entities else "-",
        }))
    return out


# ---------------------------------------------------------------------------
# Demo / tests.
# ---------------------------------------------------------------------------

def _tests() -> None:
    # The running example: an outage and its causes.
    deploy = EventMemory("e1", "deploy 42 shipped a config change to staging",
                         event_id="evt-deploy-42", content_anchor="deploy-42-config-change",
                         environment="staging", temporal_category="episodic")
    bug = EventMemory("e2", "deploy 42 caused a 500 spike on /v2/users",
                      event_id="evt-outage-7", content_anchor="outage-7",
                      environment="staging", temporal_category="episodic",
                      caused_by=("evt-deploy-42",), entities=("/v2/users",))
    fix = EventMemory("e3", "hotfix 43 reverted the config; 500s stopped",
                      event_id="evt-hotfix-43", content_anchor="hotfix-43",
                      environment="staging", temporal_category="episodic",
                      caused_by=("evt-outage-7",), entities=("/v2/users",))
    index = build_causal_index([deploy, bug, fix])

    # 1. Causal chain: a record other rows depend on as a cause is
    #    append-only -- a corrected saying must be a new row, not a retire.
    rewrite = EventMemory("n1", "deploy 42 was actually harmless",
                          event_id="evt-deploy-42", content_anchor="deploy-42-config-change",
                          environment="staging")
    assert not can_supersede(rewrite, deploy, index), "depended-on cause must not be retired"
    # 2. Same environment, leaf record (nothing depends on it): allowed.
    updated = EventMemory("n2", "hotfix 43 reverted the config; 500s stopped, latency back to baseline",
                          event_id="evt-hotfix-43", content_anchor="hotfix-43",
                          environment="staging")
    assert can_supersede(updated, fix, index), "leaf supersede allowed"
    # 3. Cross-environment: blocked, #74 behavior unchanged.
    prod_saying = EventMemory("n3", "deploy 42 shipped a config change",
                              event_id="evt-deploy-42", content_anchor="deploy-42-config-change",
                              environment="production")
    assert not can_supersede(prod_saying, deploy, index), "cross-env blocked"
    # 4. cause_chain returns the full chain with depths.
    chain = cause_chain([deploy, bug, fix], "evt-hotfix-43")
    depths = {m.memory_id: d for m, d in chain}
    assert depths == {"e3": 0, "e2": 1, "e1": 2}, depths
    # 5. Query labels all four dimensions.
    rows = query([deploy, bug, fix], environment="staging")
    labels = {m.memory_id: lab for m, lab in rows}
    assert labels["e2"]["space"] == "staging"
    assert labels["e2"]["causality"] == "evt-deploy-42"
    assert labels["e1"]["causality"] == "root"
    assert labels["e2"]["attributes"] == "/v2/users"
    # 6. Legacy rows (no new fields) behave like the #74 reference.
    legacy_old = EventMemory("l1", "/v2/users returns 200 with a trailing field",
                             environment="staging")
    legacy_new = EventMemory("l2", "/v2/users returns 200 and 401 on bad token",
                             environment="staging")
    assert can_supersede(legacy_new, legacy_old), "legacy supersede allowed"
    assert legacy_old.event_id is None and legacy_old.caused_by == ()
    # 7. Unknown cause reference: never raises, kept as-is.
    dangling = EventMemory("d1", "the retry storm followed the outage",
                           event_id="evt-retry-storm",
                           caused_by=("evt-not-yet-recorded",))
    assert dangling.caused_by == ("evt-not-yet-recorded",)
    assert build_causal_index([dangling])["evt-retry-storm"] == {"evt-not-yet-recorded"}
    # 8. Missing causal index: fail-closed. An event-aware row can never be
    #    retired on an index-less call, and the refusal is logged.
    import io
    buf = io.StringIO()
    probe = logging.StreamHandler(buf)
    probe.setLevel(logging.WARNING)
    anchor_logger = logging.getLogger("synap.event_anchor")
    anchor_logger.addHandler(probe)
    try:
        assert not can_supersede(rewrite, deploy), \
            "no index: event-aware cause cannot be verified, refuse"
        assert can_supersede(legacy_new, legacy_old), \
            "no index: legacy row keeps #74 behavior"
    finally:
        anchor_logger.removeHandler(probe)
    assert "causal_index_missing" in buf.getvalue(), "refusal must be logged"
    # 9. A superseded saying never hides its live replacement: the chain
    #    returns the live row at the event's depth, and every live saying
    #    of one event survives.
    deploy_old = EventMemory("e0", "deploy 42 shipped to staging (draft wording)",
                             event_id="evt-deploy-42", content_anchor="deploy-42-config-change",
                             environment="staging", superseded_by="e1")
    chain2 = cause_chain([deploy_old, deploy, bug, fix], "evt-hotfix-43")
    ids2 = [m.memory_id for m, _ in chain2]
    assert "e0" not in ids2 and "e1" in ids2, ids2
    assert dict((m.memory_id, d) for m, d in chain2)["e1"] == 2
    # 10. Legacy causes are protected too: a live row may reference a
    #     legacy row's memory_id as its cause.
    legacy_dep = EventMemory("l3", "the trailing field came from the legacy gateway",
                             environment="staging", caused_by=("l1",))
    legacy_index = build_causal_index([legacy_old, legacy_new, legacy_dep])
    assert not can_supersede(legacy_new, legacy_old, legacy_index), \
        "depended-on legacy cause must not be retired"
    # 11. A corrected saying that dropped a mistaken cause un-protects it:
    #     the index is built from live rows only.
    mistaken = EventMemory("m1", "the cache was the cause of the 500s",
                           event_id="evt-cache-blame", environment="staging")
    leaf_old = EventMemory("m2", "the 500s followed the cache flush",
                           event_id="evt-outage-7", environment="staging",
                           caused_by=("evt-cache-blame",), superseded_by="e2")
    clean_index = build_causal_index([mistaken, leaf_old, bug])
    assert can_supersede(EventMemory("m3", "cache blame corrected: it was the config",
                                     event_id="evt-cache-blame", environment="staging"),
                         mistaken, clean_index), \
        "a dropped cause link no longer protects the cause"
    # 12. The causality filter selects direct effects of an event.
    effects = query([deploy, bug, fix], caused_by="evt-deploy-42")
    assert [m.memory_id for m, _ in effects] == ["e2"], effects
    print("all event-anchor four-dimension tests passed")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    _tests()
