# Ingestion Worker Runtime Requirements

The SDK ingestion endpoints now enqueue work into Redis via `IngestionManager`.
To complete jobs end-to-end, the following long-running processes must be active.

## Required Processes

1. `PriorityQueueRouter`
   - Reads from priority queues:
     - `synap:ingestion:realtime`
     - `synap:ingestion:explicit`
     - `synap:ingestion:bootstrap`
   - Pushes into:
     - `synap:ingestion:stage1`

2. `Stage1Worker`
   - Reads from `synap:ingestion:stage1`
   - Writes to `synap:ingestion:stage23`

3. `Stage23Worker`
   - Reads from `synap:ingestion:stage23`
   - Writes to `synap:ingestion:stage4`

4. `Stage4Worker`
   - Reads from `synap:ingestion:stage4`
   - Persists to RDBMS, Graph, and Vector stores
   - Marks ingestion status terminal (`COMPLETED` or `FAILED`)

## Operational Checklist

- Ensure Redis is reachable via `REDIS_URL`.
- Ensure storage and provider dependencies are configured:
  - RDBMS
  - Vector store
  - Graph store
  - File store (for original payload persistence)
- Ensure workers are supervised (systemd, container orchestrator, or process manager).
- Ensure graceful shutdown signals call worker `stop()` before process exit.

## Symptoms of Missing Worker Runtime

- `POST /api/v1/memories/create` returns `queued`, but status never progresses.
- Priority queues (`realtime`/`explicit`/`bootstrap`) grow continuously.
- Stage queues remain empty because router is not running.

## Log-First Troubleshooting Flow

To trace one job end-to-end, filter logs by `ingestion_id` and/or `request_id`.

Expected event sequence:

1. API acceptance
   - `sdk_ingestion_request_received`
   - `sdk_ingestion_request_mapped`
   - `sdk_ingestion_queued`
2. Manager + queue/status
   - `ingestion_validate_passed`
   - `ingestion_rate_limit_passed`
   - `ingestion_idempotency_miss` (or `ingestion_idempotency_hit`)
   - `ingestion_queue_enqueued`
   - `ingestion_status_create`
3. Router + workers
   - `ingestion_router_routed`
   - `ingestion_worker_dequeued`
   - `ingestion_stage1_*`
   - `ingestion_stage2_completed`
   - `ingestion_stage3_completed`
   - `ingestion_stage4_persisted`
   - `ingestion_stage4_completed`
4. Failures and retries
   - `ingestion_worker_attempt_failed`
   - `ingestion_worker_retry_scheduled`
   - `ingestion_worker_sent_dlq`
   - `ingestion_worker_terminal_failed`


## Single-Instance-per-Worker-ID Requirement

Crash recovery identifies orphaned work purely by worker id: at startup, a
worker drains its own processing list (and the lists of retired worker
indexes). This only stays correct if **exactly one worker process runs per
worker_id**. A second process started with the same id would drain the list
at startup and re-queue items the first process is still working on.
`startup.py` hands out distinct index-based ids; a container orchestrator
must not run two replicas of the same stage with the same index.

## Undriveable Payloads

Items that can never be processed do not cycle forever:

- A payload whose `ingestion_id` is missing or not a UUID is dead-lettered
  immediately (DLQ entry stamped `status: FAILED`; no status row exists to
  flip, because the id never keyed one).
- Raw bytes that are not valid JSON are dead-lettered and the claim is
  released, instead of coming back after every restart.
- Valid JSON that is not an object (a list, number, string or null) is
  dead-lettered the same way: it can never drive a stage, and leaving it
  claimed would bring it back after every restart.
- An item that keeps failing outside the retry envelope (e.g. the
  next-stage enqueue) is requeued at most `MAX_REQUEUES` times (3), then
  dead-lettered with a `status: FAILED` marker — and its status row is
  flipped to `FAILED` too, so it no longer reads `processing` forever.
- A DLQ write is retried up to three attempts in the same pass; if every
  attempt fails, the item stays claimed and waits for the next restart's
  recovery — nothing is dropped.
