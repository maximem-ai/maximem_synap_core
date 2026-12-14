"""Base worker class for ingestion pipeline."""

import asyncio
import logging
import os
import time
from abc import ABC, abstractmethod
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Dict, Optional
from uuid import UUID

from redis.asyncio import Redis

from synap.cloud.agents.ingestion.models import (
    IngestionTrace,
    PipelineStage,
    IngestStatus,
)
from synap.cloud.application.ingestion.status import StatusTracker
from synap.cloud.shared.step_logger import StepLogger
from opentelemetry import context as otel_context, propagate as otel_propagate
from synap.cloud.observability.tracing import start_span, set_current_span_attributes

if TYPE_CHECKING:  # type hint only
    from synap.providers.reporting import ReportingStoreInterface


logger = logging.getLogger(__name__)


class BaseIngestionWorker(ABC):
    """
    Base class for ingestion pipeline workers.

    Handles:
    - Queue polling
    - Retry logic with exponential backoff
    - Circuit breaker for LLM failures
    - Trace emission to TimescaleDB
    - Status updates
    """

    # Queue names
    QUEUE_STAGE1 = "synap:ingestion:stage1"
    QUEUE_STAGE23 = "synap:ingestion:stage23"
    QUEUE_STAGE4 = "synap:ingestion:stage4"

    # Reliable-queue plumbing. A claimed item is MOVED onto this worker's
    # processing list (BLMOVE, atomic — the item is either still on the input
    # queue or on the processing list, never in between) and acked by removing
    # it after the result has been enqueued to the next stage. A crash between
    # the two leaves the item on the processing list; the next start of the
    # same worker_id (stable, index-based — see startup.py) re-queues it. This
    # is what a bare BRPOP could never do: an item popped but not processed
    # was simply gone, and its status row stayed `processing` forever.
    PROCESSING_KEY_PREFIX = "synap:ingestion:processing"

    # Name of the env var that sized this stage's fleet at startup (e.g.
    # "STAGE1_WORKER_COUNT" — see startup.py). Declared by each concrete
    # worker: startup recovery also drains processing lists of retired
    # workers (indexes at or above the configured live count), and this is
    # what tells a retired id from a live one. Left as None by stages that
    # do not opt in — recovery then only visits the worker's own list.
    WORKER_COUNT_ENV: Optional[str] = None

    # Retry config.
    #
    # Read the arithmetic before changing any of it: with MAX_RETRIES = 3 the delays
    # are BASE * 2^0 and BASE * 2^1, so 1s and 2s. The total budget is THREE SECONDS,
    # and MAX_DELAY_SECONDS is unreachable — the largest delay computable here is 2.
    # It is left at 60 as a ceiling for anyone who raises MAX_RETRIES, not because
    # anything waits that long today.
    #
    # This budget is for a blip, and it should stay that way. It is not, and cannot
    # be, cover for a dependency being down: if the database is away for minutes, an
    # ingestion that has already had memories extracted from it is dead-lettered
    # seconds in.
    #
    # Raising MAX_RETRIES is the wrong fix and makes something else worse. The worker
    # loop is serial — `_process_with_retry` is awaited before the next `_dequeue` —
    # so every second of backoff here is a second this worker processes nothing else.
    # A budget long enough to ride out a restart would take the stage offline for the
    # duration, trading one lost item for a stalled pipeline.
    #
    # The way back in after an outage is `python -m synap.cloud.agents.ingestion.replay`,
    # which re-drives the dead-letter queue once the dependency is healthy again.
    MAX_RETRIES = 3
    BASE_DELAY_SECONDS = 1
    MAX_DELAY_SECONDS = 60

    # Cap on out-of-band requeues (the run loop's error path, outside the
    # retry envelope above). A payload that keeps failing there — e.g. one
    # that cannot even reach the retry block — would otherwise bounce
    # between the input queue and the processing list forever. Past this
    # many requeues the item is dead-lettered with a FAILED marker instead
    # of being pushed back again.
    MAX_REQUEUES = 3

    # Fleet size assumed when WORKER_COUNT_ENV is unset. Must match the
    # default startup.py reads for the same env var: recovery classifies a
    # worker id as retired when its index is at or above the live count, so
    # a default lower than startup's makes worker-0 drain the processing
    # lists of workers that are running right now. startup.py reads this
    # constant off the concrete worker class, so the two can no longer
    # drift.
    DEFAULT_WORKER_COUNT = 1

    # Attempts to write a DLQ entry before giving up and letting the
    # exception propagate (the caller then leaves the item claimed for the
    # next restart's recovery — no loss).
    DLQ_WRITE_ATTEMPTS = 3

    # Circuit breaker (sliding window: opens if >80% of last 10 items failed)
    CIRCUIT_WINDOW_SIZE = 10
    CIRCUIT_FAILURE_RATIO = 0.8
    CIRCUIT_RESET_SECONDS = 60

    def __init__(
        self,
        redis: Redis,
        status_tracker: StatusTracker,
        reporting: "ReportingStoreInterface",
        worker_id: str,
    ):
        self._redis = redis
        self._status = status_tracker
        self._reporting = reporting
        self._worker_id = worker_id

        # Circuit breaker state (per-worker-instance, sliding window).
        # Tracks last N item outcomes (True=failed, False=success).
        # Opens if >80% of recent items failed (detects systemic issues).
        self._recent_outcomes: deque = deque(maxlen=self.CIRCUIT_WINDOW_SIZE)
        self._circuit_open_until: Optional[datetime] = None

        # Raw payload of the item currently claimed (see _dequeue). The worker
        # loop is serial, so one in-flight raw payload at a time is enough to
        # ack with the exact bytes the claim moved onto the processing list.
        self._inflight_raw: Optional[str] = None

        self._running = False

    @property
    def processing_queue(self) -> str:
        """Per-worker list holding this worker's claimed-but-unacked items."""
        return f"{self.PROCESSING_KEY_PREFIX}:{self._worker_id}"

    @property
    def tracing_span_name(self) -> str:
        """Parent OTel span name for this worker's process() call.

        Override in each concrete worker to set a clean span name
        (e.g. 'ingestion.stage1'). Default falls back to stage value.
        """
        return f"ingestion.{self.stage.value.lower()}"

    @property
    @abstractmethod
    def input_queue(self) -> str:
        """Queue to read from."""
        pass

    @property
    @abstractmethod
    def output_queue(self) -> Optional[str]:
        """Queue to write to (None for final stage)."""
        pass

    @property
    @abstractmethod
    def stage(self) -> PipelineStage:
        """Pipeline stage this worker handles."""
        pass

    @abstractmethod
    async def process(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Process a single item. Returns output for next stage."""
        pass

    async def run(self):
        """Main worker loop."""
        self._running = True
        logger.info(f"Worker {self._worker_id} starting for stage {self.stage.value}")

        # Re-queue whatever a previous run of this worker_id left unacked.
        await self._recover_inflight()

        while self._running:
            try:
                # Check circuit breaker
                if self._is_circuit_open():
                    await asyncio.sleep(1)
                    continue

                # Claim: atomically moves the item onto the processing list
                item = await self._dequeue()
                if not item:
                    # Production BLMOVE only returns empty after the full
                    # blocking timeout, so this yield costs nothing there —
                    # but a resolver that returns immediately (fakeredis does)
                    # would otherwise spin the loop without ever yielding.
                    await asyncio.sleep(0)
                    continue

                try:
                    # Process with retry
                    result = await self._process_with_retry(item)

                    if result and self.output_queue:
                        await self._enqueue_next(result)

                    # Ack only after the result is safely on the next queue
                    # (or the item reached its terminal state): a crash before
                    # this point leaves the item on the processing list for
                    # the next start to re-queue.
                    await self._ack_inflight()

                except asyncio.CancelledError:
                    # Shutdown mid-flight: leave the item on the processing
                    # list — the next start's recovery re-queues it. Do not
                    # mark FAILED or touch the DLQ: the work is not lost, and
                    # the re-driven item resolves its own status.
                    raise
                except Exception as e:
                    # Unexpected failure outside the retry envelope (e.g. the
                    # next-stage enqueue). Best-effort re-queue so the item is
                    # not stranded on the processing list until a restart —
                    # capped at MAX_REQUEUES, so an item that keeps failing
                    # here is dead-lettered with a FAILED marker instead of
                    # bouncing between the two lists forever.
                    logger.error(f"Worker error: {e}", exc_info=True)
                    requeued = await self._requeue_inflight(error=str(e))
                    if not requeued:
                        # Dead-lettered: release the claim so the item does
                        # not come back off the processing list.
                        await self._ack_inflight()
                    await asyncio.sleep(1)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Worker error: {e}", exc_info=True)
                await asyncio.sleep(1)

        logger.info(f"Worker {self._worker_id} stopped")

    async def stop(self):
        """Stop the worker gracefully."""
        self._running = False

    async def _recover_inflight(self):
        """Re-queue items a previous run of this worker_id left unacked.

        The processing list is per-worker and worker ids are index-based and
        stable across restarts, so this never touches another worker's
        in-flight item. Status rows of recovered items still read `processing`
        until the re-driven item reaches a terminal state — the item is not
        lost, and the next status update resolves the row.

        Each move is an LMOVE: the item is either still on the processing
        list or already back on the input queue, never in between. The
        RPOP + LPUSH pair this replaces had a window between the two calls
        where the item was on neither list — a crash there would have lost
        the very item this recovery exists to save.

        Beyond this worker's own list, processing lists of *retired* workers
        are drained too: when the fleet scales down (e.g. STAGE1_WORKER_COUNT
        4 → 2), workers 2 and 3 never start again, so anything left on their
        lists would stay stuck forever. Lists of live workers are skipped —
        their items are in-flight right now, not orphaned.

        Single-instance assumption: recovery identifies orphaned work purely
        by worker id, so exactly one worker process may run per worker_id.
        A second process started with the same id would drain this list at
        startup and re-queue items the first process is still working on.
        Deployments must guarantee one instance per id (startup.py hands out
        distinct index-based ids; a container orchestrator must not run two
        replicas of the same stage with the same index).
        """
        recovered = await self._drain_processing_list(self.processing_queue)
        recovered += await self._recover_retired_workers()
        if recovered:
            logger.warning(
                "ingestion_worker_recovered_inflight worker_id=%s stage=%s count=%d processing_queue=%s",
                self._worker_id, self.stage.value, recovered, self.processing_queue,
            )

    async def _drain_processing_list(self, processing_queue: str) -> int:
        """Atomically move every item on a processing list back to the input queue.

        Returns how many items were moved; on a Redis failure the items left
        behind stay on the processing list for the next recovery.
        """
        recovered = 0
        try:
            while True:
                raw = await self._redis.lmove(
                    processing_queue, self.input_queue, src="RIGHT", dest="LEFT"
                )
                if raw is None:
                    break
                recovered += 1
        except Exception as e:
            logger.warning(
                "ingestion_worker_recovery_failed worker_id=%s stage=%s processing_queue=%s recovered=%d error=%s",
                self._worker_id, self.stage.value, processing_queue, recovered, e,
            )
        return recovered

    async def _recover_retired_workers(self) -> int:
        """Drain processing lists of workers whose index is no longer deployed.

        A worker id is `<prefix>-<index>`; the same env var that sized the
        fleet at startup (see startup.py) says how many indexes are live now.
        Live indexes are skipped so in-flight work is never reclaimed, and
        lists belonging to other stages never match the scan. When the
        concrete worker does not declare its count env var — or the id is not
        index-shaped — there is no safe way to tell a retired id from a live
        one, so this stays off.
        """
        prefix = self._worker_id_prefix
        if prefix is None or self.WORKER_COUNT_ENV is None:
            return 0
        try:
            # Same default startup.py applies when the env var is unset.
            # A lower guess here would classify live workers as retired and
            # steal their in-flight items (worker-0 draining worker-1/2).
            live_count = int(os.environ.get(
                self.WORKER_COUNT_ENV, str(self.DEFAULT_WORKER_COUNT)
            ))
        except ValueError:
            logger.warning(
                "ingestion_worker_retired_scan_skipped worker_id=%s stage=%s env=%s",
                self._worker_id, self.stage.value, self.WORKER_COUNT_ENV,
            )
            return 0

        recovered = 0
        pattern = f"{self.PROCESSING_KEY_PREFIX}:{prefix}-*"
        live_prefix = f"{prefix}-"
        cursor = 0
        try:
            while True:
                cursor, keys = await self._redis.scan(
                    cursor, match=pattern, count=100
                )
                for key in keys:
                    if isinstance(key, bytes):
                        key = key.decode()
                    suffix = key[len(self.PROCESSING_KEY_PREFIX) + 1 + len(live_prefix):]
                    if not suffix.isdigit() or int(suffix) < live_count:
                        # A live worker owns this list: its items are being
                        # processed right now, not orphaned.
                        continue
                    recovered += await self._drain_processing_list(key)
                if cursor == 0:
                    break
        except Exception as e:
            logger.warning(
                "ingestion_worker_retired_scan_failed worker_id=%s stage=%s error=%s",
                self._worker_id, self.stage.value, e,
            )
        return recovered

    @property
    def _worker_id_prefix(self) -> Optional[str]:
        """Fleet prefix of an index-style worker id ('stage1-worker-3' → 'stage1-worker').

        Returns None when the id does not end in a numeric index (e.g. ad-hoc
        test ids); retired-worker recovery then does nothing.
        """
        prefix, sep, index = self._worker_id.rpartition("-")
        if not sep or not index.isdigit():
            return None
        return prefix

    async def _ack_inflight(self):
        """Remove the claimed item from the processing list (commit point)."""
        raw = self._inflight_raw
        if raw is None:
            return
        self._inflight_raw = None
        await self._redis.lrem(self.processing_queue, 1, raw)

    async def _requeue_inflight(self, error: Optional[str] = None) -> bool:
        """Best-effort: put the claimed item back on the input queue.

        Re-queue BEFORE removing from the processing list — the reverse order
        could lose the item if the process dies in between. The worst case of
        this order is a duplicate (item on both lists), which the next
        recovery re-drives; ingestion is at-least-once by design.

        Each requeue carries an attempt counter inside the payload. Past
        MAX_REQUEUES the item is dead-lettered with a FAILED marker instead
        of being pushed back again, and False is returned so the caller can
        release the claim — a payload that keeps failing outside the retry
        envelope must not cycle between the two lists forever.

        Returns True when the item was requeued (or nothing was claimed),
        False when it hit the cap and was dead-lettered instead.
        """
        raw = self._inflight_raw
        if raw is None:
            return True
        import json

        requeues = 0
        decoded = None
        try:
            decoded = json.loads(raw)
            if isinstance(decoded, dict):
                requeues = int(decoded.get("_requeues", 0)) + 1
        except Exception:  # noqa: BLE001 — the counter is best-effort
            pass
        if requeues > self.MAX_REQUEUES:
            await self._send_to_dlq(
                decoded if isinstance(decoded, dict) else {},
                f"requeued {requeues - 1} time(s) on the error path without "
                f"leaving it; giving up: {error}",
                status="FAILED",
            )
            await self._mark_requeue_cap_failed(
                decoded if isinstance(decoded, dict) else {},
                f"requeued {requeues - 1} time(s) on the error path without "
                f"leaving it; giving up: {error}",
            )
            # The claim stays on the processing list; the caller acks it.
            return False
        self._inflight_raw = None
        claimed_raw = raw
        try:
            # Rewrite the payload with the bumped counter, but LREM the
            # original bytes: the processing list holds what the claim
            # moved, and the removal must match those exact bytes.
            if isinstance(decoded, dict) and requeues:
                decoded["_requeues"] = requeues
                raw = json.dumps(decoded)
            await self._redis.lpush(self.input_queue, raw)
            await self._redis.lrem(self.processing_queue, 1, claimed_raw)
        except Exception as e:
            # Redis unreachable: the item stays on the processing list and the
            # next start's recovery picks it up.
            logger.warning(
                "ingestion_worker_requeue_failed worker_id=%s stage=%s error=%s",
                self._worker_id, self.stage.value, e,
            )
        return True

    async def _mark_requeue_cap_failed(
        self, decoded: Dict[str, Any], error: str,
    ) -> None:
        """Flip the ingestion status row to FAILED on the requeue-cap path.

        The DLQ marker alone left the status row at `processing` — the very
        symptom issue #9 set out to fix. Payloads without a usable
        ingestion id never keyed a status row (rows are created with the
        UUID at enqueue), so there is nothing to flip for those. Best
        effort: the DLQ entry is the durable record, and a status-store
        outage must not turn the cap decision into an error loop.
        """
        raw_id = decoded.get("ingestion_id") if isinstance(decoded, dict) else None
        try:
            ingestion_id = UUID(raw_id)
        except (TypeError, ValueError, AttributeError):
            return
        try:
            await self._status.update(
                ingestion_id,
                IngestStatus.FAILED,
                error_message=error,
                error_stage=self.stage.value,
            )
        except Exception as e:  # noqa: BLE001 — best effort, DLQ is the record
            logger.warning(
                "ingestion_worker_status_failed_update_error worker_id=%s stage=%s ingestion_id=%s error=%s",
                self._worker_id, self.stage.value, ingestion_id, e,
            )

    async def _dequeue(self, timeout: int = 5) -> Optional[Dict[str, Any]]:
        """Claim the next item by atomically moving it to the processing list."""
        import json
        import redis.exceptions

        try:
            payload = await self._redis.blmove(
                self.input_queue,
                self.processing_queue,
                timeout=timeout,
                src="RIGHT",
                dest="LEFT",
            )
        except redis.exceptions.TimeoutError:
            # A blocking-pop timeout means "no item available" — the same as an
            # empty return. redis-py 8.0.0 raises here instead of returning None
            # when the queue stays idle for the full blocking timeout, so treat
            # it as empty rather than letting run() log it as a worker error.
            return None
        if payload is None:
            return None
        self._inflight_raw = payload
        try:
            item = json.loads(payload)
        except (ValueError, UnicodeDecodeError):
            # The claimed bytes are not valid JSON and never will be.
            # Leaving them claimed would bring them back after every
            # restart, forever. Terminal state instead: dead-letter the
            # raw payload and release the claim.
            logger.error(
                "ingestion_worker_invalid_json worker_id=%s stage=%s input_queue=%s",
                self._worker_id, self.stage.value, self.input_queue,
            )
            await self._send_to_dlq(
                {"raw_payload": payload if isinstance(payload, str)
                 else bytes(payload).decode("utf-8", errors="replace")},
                "invalid JSON on the input queue",
                status="FAILED",
            )
            await self._ack_inflight()
            return None
        if not isinstance(item, dict):
            # Valid JSON, but not an object — a list, a number, a string,
            # null. Every stage reads dict keys off the payload, so these
            # can never drive the pipeline, and leaving them claimed would
            # bring them back after every restart (the decode succeeds, so
            # neither the invalid-JSON path above nor the retry envelope
            # catches them — the run loop's error path just requeues).
            # Terminal state instead: dead-letter the raw payload and
            # release the claim.
            logger.error(
                "ingestion_worker_non_object_json worker_id=%s stage=%s input_queue=%s",
                self._worker_id, self.stage.value, self.input_queue,
            )
            await self._send_to_dlq(
                {"raw_payload": payload if isinstance(payload, str)
                 else bytes(payload).decode("utf-8", errors="replace")},
                "valid JSON but not an object on the input queue",
                status="FAILED",
            )
            await self._ack_inflight()
            return None
        # Internal requeue counter (see _requeue_inflight): plumbing for the
        # error path only — never forwarded to process() or the next stage.
        if isinstance(item, dict):
            item.pop("_requeues", None)
        logger.info(
            "ingestion_worker_dequeued worker_id=%s stage=%s ingestion_id=%s input_queue=%s processing_queue=%s",
            self._worker_id,
            self.stage.value,
            item.get("ingestion_id"),
            self.input_queue,
            self.processing_queue,
        )
        return item

    async def _enqueue_next(self, payload: Dict[str, Any]):
        """Enqueue result to next stage's queue."""
        import json

        queue_len = await self._redis.lpush(self.output_queue, json.dumps(payload))
        logger.info(
            "ingestion_worker_enqueued_next worker_id=%s stage=%s ingestion_id=%s output_queue=%s output_queue_length=%s",
            self._worker_id,
            self.stage.value,
            payload.get("ingestion_id"),
            self.output_queue,
            queue_len,
        )

    async def _process_with_retry(
        self,
        payload: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Process with exponential backoff retry."""
        try:
            ingestion_id = UUID(payload.get("ingestion_id"))
        except (TypeError, ValueError):
            # A payload without a usable ingestion id raises before the
            # retry block, so the run loop's error path would requeue it
            # and the same line would raise again — forever. It can never
            # succeed, so the attempt cap is zero: dead-letter immediately
            # with a FAILED marker. There is no status row to flip: the id
            # never keyed one (rows are created with the UUID at enqueue),
            # so the FAILED state lives on the DLQ entry.
            raw_id = payload.get("ingestion_id")
            logger.error(
                "ingestion_worker_invalid_ingestion_id worker_id=%s stage=%s ingestion_id=%r",
                self._worker_id, self.stage.value, raw_id,
            )
            await self._send_to_dlq(
                payload, f"invalid ingestion_id: {raw_id!r}", status="FAILED",
            )
            return None
        last_error = None

        # Restore the trace context from the originating HTTP request so that
        # all worker spans appear as children of sdk.memory.create in the tracing backend.
        _trace_carrier = payload.get("_otel_context") or {}
        _parent_ctx = otel_propagate.extract(_trace_carrier)
        _ctx_token = otel_context.attach(_parent_ctx)

        # Calculate how long this item waited in the Redis queue before being picked up.
        _queue_wait_ms: Optional[float] = None
        _enqueued_at_str = payload.get("enqueued_at")
        if _enqueued_at_str:
            try:
                _enqueued_at = datetime.fromisoformat(_enqueued_at_str)
                if _enqueued_at.tzinfo is None:
                    _enqueued_at = _enqueued_at.replace(tzinfo=timezone.utc)
                _queue_wait_ms = round(
                    (datetime.now(timezone.utc) - _enqueued_at).total_seconds() * 1000, 2
                )
            except Exception:
                pass

        try:
            for attempt in range(self.MAX_RETRIES):
                trace_start = datetime.now(timezone.utc)
                t_attempt_start = time.monotonic()

                async with start_span(
                    self.tracing_span_name,
                    {
                        "synap.ingestion_id": str(ingestion_id),
                        "synap.stage": self.stage.value,
                        "synap.worker_id": self._worker_id,
                        "synap.attempt": attempt + 1,
                        "synap.max_retries": self.MAX_RETRIES,
                        "synap.queue_wait_ms": _queue_wait_ms if _queue_wait_ms is not None else -1,
                    },
                ):
                    try:
                        trace_fields = self._trace_fields(payload)
                        set_current_span_attributes({
                            "synap.request_id": trace_fields.get("request_id") or "",
                            "synap.correlation_id": trace_fields.get("correlation_id") or "",
                        })
                        logger.info(
                            "ingestion_worker_attempt_start worker_id=%s stage=%s attempt=%s ingestion_id=%s request_id=%s correlation_id=%s",
                            self._worker_id,
                            self.stage.value,
                            attempt + 1,
                            trace_fields["ingestion_id"],
                            trace_fields["request_id"],
                            trace_fields["correlation_id"],
                        )

                        # Step logging for request (on first attempt only)
                        if attempt == 0:
                            step_logger = StepLogger(f"IngestionWorker.{self.stage.value}")
                            step_logger.log_request(
                                payload=payload,
                                correlation_id=trace_fields["correlation_id"],
                            )

                        # Update status to processing
                        # Set started_at on first attempt only
                        status_updates = {"current_stage": self.stage.value}
                        if attempt == 0:
                            status_updates["started_at"] = datetime.now(timezone.utc)

                        await self._status.update(
                            ingestion_id,
                            IngestStatus.PROCESSING,
                            **status_updates,
                        )

                        # Process
                        result = await self.process(payload)

                        # Record success in sliding window
                        self._recent_outcomes.append(False)

                        attempt_ms = round((time.monotonic() - t_attempt_start) * 1000, 2)
                        set_current_span_attributes({
                            "synap.success": True,
                            "synap.attempt_duration_ms": attempt_ms,
                            "synap.has_output": result is not None,
                        })

                        # Emit success trace
                        await self._emit_trace(
                            ingestion_id=ingestion_id,
                            started_at=trace_start,
                            success=True,
                            payload=payload,
                            result=result,
                        )
                        logger.info(
                            "ingestion_worker_attempt_success worker_id=%s stage=%s attempt=%s ingestion_id=%s",
                            self._worker_id,
                            self.stage.value,
                            attempt + 1,
                            ingestion_id,
                        )

                        # Step logging for response (on first successful attempt)
                        if attempt == 0:
                            step_logger.log_response(
                                response=result,
                                status_code=200,
                                success=True,
                                correlation_id=trace_fields["correlation_id"],
                            )

                        # Propagate current span context into the next-stage payload
                        # so all stage spans appear as a connected waterfall in Tempo.
                        if result is not None:
                            _next_carrier: Dict[str, str] = {}
                            otel_propagate.inject(_next_carrier)
                            if _next_carrier:
                                result["_otel_context"] = _next_carrier

                        return result

                    except Exception as e:
                        last_error = e
                        trace_fields = self._trace_fields(payload)
                        attempt_ms = round((time.monotonic() - t_attempt_start) * 1000, 2)
                        set_current_span_attributes({
                            "synap.success": False,
                            "synap.error": True,
                            "synap.error_type": type(e).__name__,
                            "synap.attempt_duration_ms": attempt_ms,
                        })
                        logger.warning(
                            "ingestion_worker_attempt_failed worker_id=%s stage=%s attempt=%s ingestion_id=%s request_id=%s correlation_id=%s error=%s",
                            self._worker_id,
                            self.stage.value,
                            attempt + 1,
                            trace_fields["ingestion_id"],
                            trace_fields["request_id"],
                            trace_fields["correlation_id"],
                            e,
                        )

                        # Emit failure trace
                        await self._emit_trace(
                            ingestion_id=ingestion_id,
                            started_at=trace_start,
                            success=False,
                            payload=payload,
                            error=str(e),
                        )

                        # Calculate backoff
                        if attempt < self.MAX_RETRIES - 1:
                            delay = min(
                                self.BASE_DELAY_SECONDS * (2 ** attempt),
                                self.MAX_DELAY_SECONDS,
                            )
                            logger.info(
                                "ingestion_worker_retry_scheduled worker_id=%s stage=%s next_attempt=%s delay_seconds=%s ingestion_id=%s",
                                self._worker_id,
                                self.stage.value,
                                attempt + 2,
                                delay,
                                ingestion_id,
                            )
                            await asyncio.sleep(delay)

            # All retries failed - record failure in sliding window and check circuit breaker
            self._recent_outcomes.append(True)
            if (len(self._recent_outcomes) >= self.CIRCUIT_WINDOW_SIZE and
                    sum(self._recent_outcomes) / len(self._recent_outcomes) >= self.CIRCUIT_FAILURE_RATIO):
                self._circuit_open_until = datetime.now(timezone.utc) + \
                    timedelta(seconds=self.CIRCUIT_RESET_SECONDS)
                logger.warning(
                    "Circuit breaker opened for %s (%d/%d recent items failed)",
                    self.stage.value,
                    sum(self._recent_outcomes),
                    len(self._recent_outcomes),
                )

            # Send to DLQ
            await self._send_to_dlq(payload, str(last_error))
            await self._status.update(
                ingestion_id,
                IngestStatus.FAILED,
                error_message=str(last_error),
                error_stage=self.stage.value,
            )
            logger.error(
                "ingestion_worker_terminal_failed worker_id=%s stage=%s ingestion_id=%s error=%s",
                self._worker_id,
                self.stage.value,
                ingestion_id,
                last_error,
            )

            return None
        finally:
            # Always detach the propagated context — prevents leaking into
            # subsequent tasks running on the same event loop worker.
            otel_context.detach(_ctx_token)

    async def _emit_trace(
        self,
        ingestion_id: UUID,
        started_at: datetime,
        success: bool,
        payload: Dict[str, Any],
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ):
        """Emit trace to TimescaleDB."""
        from uuid import uuid4
        import hashlib

        trace = {
            "trace_id": str(uuid4()),
            "ingestion_id": str(ingestion_id),
            "worker_id": self._worker_id,
            "stage": self.stage.value,
            "input_hash": hashlib.sha256(
                str(payload).encode()
            ).hexdigest()[:16],
            "output_hash": hashlib.sha256(
                str(result).encode()
            ).hexdigest()[:16] if result else None,
            "success": success,
            "error": error,
            "started_at": started_at.isoformat(),
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "processing_time_ms": int(
                (datetime.now(timezone.utc) - started_at).total_seconds() * 1000
            ),
        }

        await asyncio.to_thread(
            self._reporting.write_metric,
            metric_name="ingestion_trace",
            value=1 if success else 0,
            tags=trace,
        )

    async def _send_to_dlq(
        self, payload: Dict[str, Any], error: str,
        status: Optional[str] = None,
    ):
        """Send failed item to per-client dead letter queue.

        `status` stamps a terminal-state marker on the DLQ entry for paths
        that never had (or never reached) a status row — e.g. a payload
        whose ingestion id cannot be parsed.
        """
        import json

        # Dead-letter sources include malformed payloads, so the nested
        # client-id lookup must not assume dict shapes anywhere.
        request = payload.get("request")
        scope = request.get("scope") if isinstance(request, dict) else None
        client_id = (
            payload.get("client_id")
            or (scope.get("client_id") if isinstance(scope, dict) else None)
            or "_unknown"
        )
        dlq_key = f"synap:ingestion:dlq:{self.stage.value}:{client_id}"
        dlq_payload = {
            **payload,
            "error": error,
            "failed_at": datetime.now(timezone.utc).isoformat(),
            "worker_id": self._worker_id,
        }
        if status is not None:
            dlq_payload["status"] = status
        # Bounded retry: a transient Redis blip used to skip the caller's ack
        # and leave the item to come back after the next restart. A couple of
        # immediate retries rides out the blip without changing the
        # at-least-once contract. If every attempt fails, the exception
        # propagates: the caller skips the ack and the item waits for the
        # next restart's recovery — no loss, same as before.
        last_error: Optional[Exception] = None
        for attempt in range(1, self.DLQ_WRITE_ATTEMPTS + 1):
            try:
                dlq_len = await self._redis.lpush(dlq_key, json.dumps(dlq_payload))
                break
            except Exception as e:
                last_error = e
                logger.warning(
                    "ingestion_worker_dlq_write_retry worker_id=%s stage=%s dlq=%s attempt=%d/%d error=%s",
                    self._worker_id, self.stage.value, dlq_key,
                    attempt, self.DLQ_WRITE_ATTEMPTS, e,
                )
        else:
            raise last_error
        logger.error(
            "ingestion_worker_sent_dlq worker_id=%s stage=%s ingestion_id=%s dlq=%s dlq_length=%s error=%s",
            self._worker_id,
            self.stage.value,
            payload.get("ingestion_id"),
            dlq_key,
            dlq_len,
            error,
        )

    def _is_circuit_open(self) -> bool:
        """Check if circuit breaker is open."""
        if self._circuit_open_until is None:
            return False
        if datetime.now(timezone.utc) > self._circuit_open_until:
            self._circuit_open_until = None
            self._recent_outcomes.clear()
            logger.info(f"Circuit breaker reset for {self.stage.value}")
            return False
        return True

    def _trace_fields(self, payload: Dict[str, Any]) -> Dict[str, Optional[str]]:
        """Best-effort extraction for correlation-friendly logs."""
        request = payload.get("request", {}) if isinstance(payload, dict) else {}
        metadata = request.get("metadata", {}) if isinstance(request, dict) else {}
        trace = metadata.get("_trace", {}) if isinstance(metadata, dict) else {}
        return {
            "ingestion_id": payload.get("ingestion_id") if isinstance(payload, dict) else None,
            "request_id": request.get("request_id") if isinstance(request, dict) else None,
            "correlation_id": trace.get("correlation_id") if isinstance(trace, dict) else None,
        }
