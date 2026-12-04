# Removing the cascading stages (knowledge update)

## Context

Ingestion v1 had a cascade phase in knowledge-update detection: after the
classifier compared a new memory against similar stored ones, each verdict was
propagated over top-15 NEW-embedding neighbour sweeps, retiring or dropping
further memories downstream of the first match.

## Decision

The cascade phase was removed, with no replacement. By default, each
classification (`SUPERSEDE`, `NONE`, `ENRICH`, `UNRELATED`) applies only to
the pair it was made for.

Optional `SYNAP_KU_VALUE_SIBLING_SWEEP` (off by default): when enabled, a
successful supersede also retires other memories carrying the old value.

## Rationale

Internal testing before the open-source release found the cascade amplified
per-decision errors 5-14x via the top-15 neighbour sweeps, over-deleting
live memories, with no analog in any comparable system. That test data is
not in this repo. A wrong verdict on one pair stayed cheap; the same verdict
pushed through the cascade multiplied into many wrong retirements.

## Alternatives and consequences

- Keep the cascade with tighter thresholds: a possible alternative that has
  not been tried. Tighter thresholds might reduce how often one wrong
  `SUPERSEDE` or `NONE` multiplies downstream, but this has not been tested.
- Accept missed propagations: a memory a cascade would have retired now
  survives until a direct comparison catches it. That cost was judged smaller
  than mass over-deletion.

## References

- `synap/cloud/agents/ingestion/pipeline/knowledge_update.py` (module
  docstring) and the matching comment in
  `synap/cloud/agents/ingestion/pipeline/stage4_organization.py`: the primary
  record of the removal and the 5-14x figure.
- Issue [#67](https://github.com/maximem-ai/maximem_synap_core/issues/67),
  item 1, which asked for this note. The 5-14x figure comes from internal
  testing before the open-source release, quoted from the in-code record and
  not measured anew here; that test data is not in this repo.
- The removal predates the public history: the first open-source commit
  already ships v2 without the cascade, so there is no separate removal
  commit to cite. No further amplification data was found in
  `benchmarks/RESULTS.md` or `benchmarks/METHODOLOGY.md`.
