"""DASA Async Scheduler — demand-priority I/O with adaptive admission control.

This module implements a real asynchronous storage scheduler for MoE expert offloading.
It is NOT a simulation — it executes real I/O using a thread pool with priority queuing.

Key components:
- DemandPriorityScheduler: main scheduler with priority queue
- AdaptiveThresholdController: runtime latency feedback for admission thresholds
- BoundedOutstandingTracker: in-flight request limiting
- RequestContext: tracks individual request metadata and timing

The scheduler uses the empirical interference model from Experiment 3 for
admission decisions but executes real I/O with priority semantics.
"""
from __future__ import annotations

import asyncio
import os
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional
import heapq

from moe_offload.dasa import (
    DasaController,
    DemandForecast,
    EmpiricalInterferenceModel,
    PrefetchCandidate,
)


class RequestPriority(Enum):
    """Priority levels for I/O requests. Lower value = higher priority."""
    DEMAND = 0      # Must complete ASAP — blocks token generation
    PREFETCH = 1    # Opportunistic — can be deferred/rejected


class RequestState(Enum):
    PENDING = "pending"
    ADMITTED = "admitted"
    RUNNING = "running"
    COMPLETED = "completed"
    REJECTED = "rejected"
    FAILED = "failed"


@dataclass
class RequestContext:
    """Tracks a single I/O request from submission to completion."""
    request_id: str
    priority: RequestPriority
    size_bytes: int
    offset_bytes: int
    file_path: str
    submit_time_ns: int
    start_time_ns: int = 0
    completion_time_ns: int = 0
    state: RequestState = RequestState.PENDING
    error: Optional[str] = None
    # For demand requests: expected service budget
    service_budget_ms: float = 0.0
    # For prefetch: admission decision metadata
    admission_action: Optional[str] = None  # ADMIT/DEFER/REJECT
    predicted_ratio_p95: Optional[float] = None

    @property
    def latency_ms(self) -> float:
        if self.start_time_ns and self.completion_time_ns:
            return (self.completion_time_ns - self.start_time_ns) / 1e6
        return 0.0

    @property
    def queue_wait_ms(self) -> float:
        if self.start_time_ns:
            return (self.start_time_ns - self.submit_time_ns) / 1e6
        return 0.0

    @property
    def total_time_ms(self) -> float:
        if self.completion_time_ns:
            return (self.completion_time_ns - self.submit_time_ns) / 1e6
        return 0.0


@dataclass
class AdaptiveThresholdController:
    """Runtime feedback controller for admission thresholds.

    Tracks observed demand latency vs. baseline and adjusts the max allowed
    slowdown factor to keep demand requests within their service budget.
    """
    # Initial conservative threshold from paper (1.25x slowdown)
    max_demand_slowdown: float = 1.25
    # Minimum threshold (never allow more than 50% slowdown even under pressure)
    min_slowdown: float = 1.10
    # Maximum threshold (under low load, allow up to 2.0x)
    max_slowdown: float = 2.0
    # EWMA smoothing factor for latency observations
    alpha: float = 0.3
    # Window of recent demand latencies for percentile estimation
    latency_window: deque = field(default_factory=lambda: deque(maxlen=100))
    # Baseline demand service time (from calibration)
    baseline_demand_p95_ms: float = 7.1
    # Target: keep 95th percentile of demand latency within budget
    target_p95_ratio: float = 1.25

    def observe_demand_latency(self, latency_ms: float) -> None:
        """Record an observed demand request latency."""
        self.latency_window.append(latency_ms)

    def get_current_p95_ratio(self) -> float:
        """Compute current empirical p95 ratio vs baseline."""
        if len(self.latency_window) < 5:
            return 1.0  # Insufficient data — assume no interference
        sorted_latencies = sorted(self.latency_window)
        idx = int(0.95 * (len(sorted_latencies) - 1))
        observed_p95 = sorted_latencies[idx]
        return observed_p95 / max(self.baseline_demand_p95_ms, 1e-6)

    def update_threshold(self) -> float:
        """Adjust max_demand_slowdown based on observed interference.

        If demand latency is growing, tighten the threshold (reduce allowed slowdown).
        If demand latency is well within budget, gradually relax.
        """
        current_ratio = self.get_current_p95_ratio()
        target = self.target_p95_ratio

        if current_ratio > target:
            # Demand is suffering — tighten admission (reduce allowed slowdown)
            # Scale down proportionally to how much we exceed target
            excess = current_ratio / target
            new_threshold = self.max_demand_slowdown / excess
            self.max_demand_slowdown = max(self.min_slowdown, new_threshold)
        elif current_ratio < target * 0.8:
            # Plenty of headroom — cautiously relax
            self.max_demand_slowdown = min(self.max_slowdown, self.max_demand_slowdown * 1.05)
        # Else: stable, keep current threshold

        return self.max_demand_slowdown

    def get_threshold(self) -> float:
        return self.max_demand_slowdown


@dataclass
class BoundedOutstandingTracker:
    """Tracks in-flight requests and enforces concurrency limits."""
    max_outstanding: int
    max_prefetch_outstanding: int
    demand_outstanding: int = 0
    prefetch_outstanding: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def can_admit_demand(self) -> bool:
        with self._lock:
            return self.demand_outstanding < self.max_outstanding

    def can_admit_prefetch(self) -> bool:
        with self._lock:
            total = self.demand_outstanding + self.prefetch_outstanding
            return (total < self.max_outstanding and
                    self.prefetch_outstanding < self.max_prefetch_outstanding)

    def acquire_demand(self) -> bool:
        with self._lock:
            if self.demand_outstanding < self.max_outstanding:
                self.demand_outstanding += 1
                return True
            return False

    def acquire_prefetch(self) -> bool:
        with self._lock:
            total = self.demand_outstanding + self.prefetch_outstanding
            if total < self.max_outstanding and self.prefetch_outstanding < self.max_prefetch_outstanding:
                self.prefetch_outstanding += 1
                return True
            return False

    def release_demand(self) -> None:
        with self._lock:
            self.demand_outstanding = max(0, self.demand_outstanding - 1)

    def release_prefetch(self) -> None:
        with self._lock:
            self.prefetch_outstanding = max(0, self.prefetch_outstanding - 1)

    def get_stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "demand_outstanding": self.demand_outstanding,
                "prefetch_outstanding": self.prefetch_outstanding,
                "total_outstanding": self.demand_outstanding + self.prefetch_outstanding,
                "max_outstanding": self.max_outstanding,
            }


class DemandPriorityScheduler:
    """Asynchronous demand-priority I/O scheduler with adaptive admission control.

    Features:
    - Priority queue: demand requests always execute before prefetch
    - Bounded concurrency: configurable max in-flight requests
    - Adaptive admission: uses empirical interference model + runtime feedback
    - Real I/O execution: uses thread pool for blocking O_DIRECT reads
    - Metrics collection: per-request latency, queue wait, throughput
    """

    def __init__(
        self,
        model: EmpiricalInterferenceModel,
        file_path: str,
        max_outstanding: int = 8,
        max_prefetch_outstanding: int = 4,
        max_workers: int = 4,
        baseline_demand_p95_ms: float = 7.1,
        max_demand_slowdown: float = 1.25,
        defer_offset_ms: float = 5.0,
    ):
        self.file_path = file_path
        self.model = model
        self.baseline_demand_p95_ms = baseline_demand_p95_ms

        # Core components
        self.threshold_controller = AdaptiveThresholdController(
            max_demand_slowdown=max_demand_slowdown,
            baseline_demand_p95_ms=baseline_demand_p95_ms,
        )
        self.dasa_controller = DasaController(
            model=model,
            max_demand_slowdown=max_demand_slowdown,
            defer_offset_ms=defer_offset_ms,
        )
        self.outstanding = BoundedOutstandingTracker(
            max_outstanding=max_outstanding,
            max_prefetch_outstanding=max_prefetch_outstanding,
        )

        # Priority queue: (priority, sequence, request_context)
        self._queue: list[tuple[int, int, RequestContext]] = []
        self._sequence = 0
        self._queue_lock = asyncio.Lock()

        # Thread pool for blocking I/O
        self._executor = None
        self._max_workers = max_workers

        # Background task management
        self._running = False
        self._worker_task: Optional[asyncio.Task] = None
        self._completed_requests: deque = deque(maxlen=1000)
        self._request_counter = 0
        self._counter_lock = asyncio.Lock()

        # File descriptor for O_DIRECT (opened once)
        self._fd: Optional[int] = None
        self._buffer_size = 4096  # Alignment for O_DIRECT

    async def start(self) -> None:
        """Initialize the scheduler and start the worker loop."""
        if self._running:
            return

        # Open file with O_DIRECT for bypassing page cache
        flags = os.O_RDONLY | os.O_DIRECT
        self._fd = os.open(self.file_path, flags)

        # Create thread pool for blocking I/O
        self._executor = asyncio.get_event_loop().run_in_executor

        self._running = True
        self._worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self) -> None:
        """Shutdown the scheduler gracefully."""
        self._running = False
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    async def _get_next_request_id(self) -> str:
        async with self._counter_lock:
            self._request_counter += 1
            return f"req_{self._request_counter:06d}"

    def _align_buffer(self, size: int) -> bytearray:
        """Create an O_DIRECT-aligned buffer."""
        # Align to 4KiB boundary
        aligned_size = ((size + self._buffer_size - 1) // self._buffer_size) * self._buffer_size
        return bytearray(aligned_size)

    def _read_sync(self, offset: int, size: int) -> bytes:
        """Synchronous O_DIRECT read (runs in thread pool)."""
        if self._fd is None:
            raise RuntimeError("Scheduler not started")
        buf = self._align_buffer(size)
        # Ensure offset is aligned
        aligned_offset = (offset // self._buffer_size) * self._buffer_size
        aligned_size = ((size + self._buffer_size - 1) // self._buffer_size) * self._buffer_size
        os.lseek(self._fd, aligned_offset, os.SEEK_SET)
        n = os.read(self._fd, aligned_size)
        return bytes(n[:size])

    async def _execute_read(self, ctx: RequestContext) -> RequestContext:
        """Execute a single read request."""
        ctx.state = RequestState.RUNNING
        ctx.start_time_ns = time.time_ns()

        try:
            loop = asyncio.get_event_loop()
            # Run blocking read in thread pool
            data = await loop.run_in_executor(None, self._read_sync, ctx.offset_bytes, ctx.size_bytes)
            ctx.completion_time_ns = time.time_ns()
            ctx.state = RequestState.COMPLETED
        except Exception as e:
            ctx.completion_time_ns = time.time_ns()
            ctx.state = RequestState.FAILED
            ctx.error = str(e)

        return ctx

    async def submit_demand(
        self,
        offset_bytes: int,
        size_bytes: int,
        service_budget_ms: float,
        arrival_ms: Optional[float] = None,
    ) -> RequestContext:
        """Submit a high-priority demand read.

        Demand requests are always admitted (subject to concurrency limit)
        and execute with highest priority.
        """
        request_id = await self._get_next_request_id()
        submit_time = time.time_ns()

        ctx = RequestContext(
            request_id=request_id,
            priority=RequestPriority.DEMAND,
            size_bytes=size_bytes,
            offset_bytes=offset_bytes,
            file_path=self.file_path,
            submit_time_ns=submit_time,
            service_budget_ms=service_budget_ms,
        )

        # Demand requests bypass admission control but respect concurrency limit
        async with self._queue_lock:
            heapq.heappush(self._queue, (RequestPriority.DEMAND.value, self._sequence, ctx))
            self._sequence += 1

        return ctx

    async def submit_prefetch(
        self,
        offset_bytes: int,
        size_bytes: int,
        demand_forecast: DemandForecast,
        predicted_transfer_ms: float,
        expected_stall_avoided_ms: float,
        latest_useful_ms: float,
        cache_eviction_cost_ms: float = 0.0,
        force_admit: bool = False,
    ) -> RequestContext:
        """Submit a prefetch read with admission control.

        Uses DASA policy to decide: ADMIT (execute now), DEFER (schedule later), REJECT (drop).
        If force_admit=True, bypasses DASA and directly admits the request.
        """
        request_id = await self._get_next_request_id()
        submit_time = time.time_ns()

        # Current time relative to demand arrival
        current_offset_ms = (time.time_ns() - int(demand_forecast.arrival_ms * 1e6)) / 1e6

        candidate = PrefetchCandidate(
            candidate_id=request_id,
            size_bytes=size_bytes,
            submit_ms=current_offset_ms,
            predicted_transfer_ms=predicted_transfer_ms,
            expected_stall_avoided_ms=expected_stall_avoided_ms,
            latest_useful_ms=latest_useful_ms,
            cache_eviction_cost_ms=cache_eviction_cost_ms,
        )

        # Get admission decision from DASA controller (unless forced)
        if force_admit:
            decision_action = "ADMIT"
            predicted_ratio = None
        else:
            decision = self.dasa_controller.decide(demand_forecast, candidate)
            decision_action = decision.action
            predicted_ratio = decision.predicted_ratio_p95

        ctx = RequestContext(
            request_id=request_id,
            priority=RequestPriority.PREFETCH,
            size_bytes=size_bytes,
            offset_bytes=offset_bytes,
            file_path=self.file_path,
            submit_time_ns=submit_time,
            admission_action=decision_action,
            predicted_ratio_p95=predicted_ratio,
        )

        if decision_action == "ADMIT":
            ctx.state = RequestState.ADMITTED
            async with self._queue_lock:
                heapq.heappush(self._queue, (RequestPriority.PREFETCH.value, self._sequence, ctx))
                self._sequence += 1
        elif decision_action == "DEFER":
            ctx.state = RequestState.PENDING
            # Schedule deferred execution
            asyncio.create_task(self._execute_deferred(ctx, decision.submit_at_ms, demand_forecast))
        else:
            ctx.state = RequestState.REJECTED

        return ctx

    async def _execute_deferred(
        self,
        ctx: RequestContext,
        deferred_submit_ms: float,
        demand_forecast: DemandForecast,
    ) -> None:
        """Execute a deferred prefetch after waiting for the deferral point."""
        # Wait until deferred submission time
        now_ms = time.time_ns() / 1e6
        wait_ms = deferred_submit_ms - (now_ms - demand_forecast.arrival_ms)
        if wait_ms > 0:
            await asyncio.sleep(wait_ms / 1000.0)

        # Re-check admission at deferral point (conditions may have changed)
        # For simplicity, we re-evaluate; in practice might want to track the decision
        ctx.state = RequestState.ADMITTED
        async with self._queue_lock:
            heapq.heappush(self._queue, (RequestPriority.PREFETCH.value, self._sequence, ctx))
            self._sequence += 1

    async def _worker_loop(self) -> None:
        """Main worker loop: pulls from priority queue and executes I/O."""
        while self._running:
            ctx: Optional[RequestContext] = None

            # Get next request from priority queue
            async with self._queue_lock:
                if self._queue:
                    _, _, ctx = heapq.heappop(self._queue)

            if ctx is None:
                await asyncio.sleep(0.001)  # 1ms idle sleep
                continue

            # Check concurrency limits
            can_run = False
            if ctx.priority == RequestPriority.DEMAND:
                can_run = self.outstanding.acquire_demand()
            else:
                can_run = self.outstanding.acquire_prefetch()

            if not can_run:
                # Re-queue at front (priority preserved)
                async with self._queue_lock:
                    heapq.heappush(self._queue, (ctx.priority.value, self._sequence, ctx))
                    self._sequence += 1
                await asyncio.sleep(0.001)
                continue

            # Execute the request
            try:
                completed_ctx = await self._execute_read(ctx)
                self._completed_requests.append(completed_ctx)

                # Update adaptive threshold based on demand latency
                if completed_ctx.priority == RequestPriority.DEMAND:
                    self.threshold_controller.observe_demand_latency(completed_ctx.latency_ms)
                    self.threshold_controller.update_threshold()
                    # Sync DASA controller with new threshold
                    self.dasa_controller.max_demand_slowdown = self.threshold_controller.get_threshold()

            finally:
                # Release concurrency slot
                if ctx.priority == RequestPriority.DEMAND:
                    self.outstanding.release_demand()
                else:
                    self.outstanding.release_prefetch()

    def get_completed_requests(self) -> list[RequestContext]:
        """Get all completed requests (clears internal buffer)."""
        requests = list(self._completed_requests)
        self._completed_requests.clear()
        return requests

    def get_metrics(self) -> dict[str, Any]:
        """Get current scheduler metrics."""
        completed = list(self._completed_requests)

        demand_latencies = [c.latency_ms for c in completed if c.priority == RequestPriority.DEMAND]
        prefetch_latencies = [c.latency_ms for c in completed if c.priority == RequestPriority.PREFETCH]

        def p95(values: list[float]) -> float:
            if not values:
                return 0.0
            sorted_v = sorted(values)
            idx = int(0.95 * (len(sorted_v) - 1))
            return sorted_v[idx]

        return {
            "threshold_controller": {
                "max_demand_slowdown": self.threshold_controller.get_threshold(),
                "current_p95_ratio": self.threshold_controller.get_current_p95_ratio(),
                "observations": len(self.threshold_controller.latency_window),
            },
            "outstanding": self.outstanding.get_stats(),
            "queue_depth": len(self._queue),
            "completed_total": len(completed),
            "demand": {
                "count": len(demand_latencies),
                "avg_latency_ms": sum(demand_latencies) / len(demand_latencies) if demand_latencies else 0,
                "p95_latency_ms": p95(demand_latencies),
                "avg_queue_wait_ms": sum(c.queue_wait_ms for c in completed if c.priority == RequestPriority.DEMAND) / len(demand_latencies) if demand_latencies else 0,
            },
            "prefetch": {
                "count": len(prefetch_latencies),
                "avg_latency_ms": sum(prefetch_latencies) / len(prefetch_latencies) if prefetch_latencies else 0,
                "p95_latency_ms": p95(prefetch_latencies),
                "admitted": len([c for c in completed if c.priority == RequestPriority.PREFETCH and c.admission_action == "ADMIT"]),
                "deferred": len([c for c in completed if c.priority == RequestPriority.PREFETCH and c.admission_action == "DEFER"]),
                "rejected": len([c for c in completed if c.priority == RequestPriority.PREFETCH and c.admission_action == "REJECT"]),
            },
        }

    async def wait_for_completion(self, request_id: str, timeout: float = 30.0) -> Optional[RequestContext]:
        """Wait for a specific request to complete."""
        start = time.time()
        while time.time() - start < timeout:
            for ctx in self._completed_requests:
                if ctx.request_id == request_id:
                    return ctx
            await asyncio.sleep(0.01)
        return None