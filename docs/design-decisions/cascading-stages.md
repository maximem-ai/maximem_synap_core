# Removing the cascading stages (knowledge update)

## Context

Ingestion v1 had a cascade phase in knowledge-update detection: after the
classifier compared a new memory against similar stored ones, each verdict was
propagated over top-15 NEW-embedding neighbour sweeps, retiring or dropping
further memories downstream of the first match.

## Decision

The cascade phase was removed, with no replacement. Each classification
(`SUPERSEDE`, `NONE`, `ENRICH`, `UNRELATED`) now applies only to the pair it
was made for.

## Rationale

Empirical evidence showed the cascade amplified per-decision errors 5-14x via
the top-15 neighbour sweeps, over-deleting live memories, with no analog in
any comparable system. A wrong verdict on one pair stayed cheap; the same
verdict pushed through the cascade multiplied into many wrong retirements.

## Alternatives and consequences

- Keep the cascade with tighter thresholds: rejected. The amplification is
  structural — one wrong `SUPERSEDE` or `NONE` still multiplies downstream —
  so tuning cannot fix it.
- Accept missed propagations: a memory a cascade would have retired now
  survives until a direct comparison catches it. That cost was judged smaller
  than mass over-deletion.

## References

- `synap/cloud/agents/ingestion/pipeline/knowledge_update.py` (module
  docstring) and the matching comment in
  `synap/cloud/agents/ingestion/pipeline/stage4_organization.py`: the primary
  record of the removal and the 5-14x figure.
- Issue [#67](https://github.com/maximem-ai/maximem_synap_core/issues/67),
  item 1, which asked for this note. The 5-14x figure is quoted from the
  in-code record, not measured anew here.
- The removal predates the public history: the first open-source commit
  already ships v2 without the cascade, so there is no separate removal
  commit to cite. No further amplification data was found in
  `benchmarks/RESULTS.md` or `benchmarks/METHODOLOGY.md`.
