"""Real I/O benchmark for MoE expert prefetch strategies using actual DASA scheduler.

This benchmark creates synthetic expert files on disk and uses the real
DemandPriorityScheduler with O_DIRECT I/O to measure actual performance.

Strategies compared:
1. NO_PREFETCH - Demand reads only via scheduler
2. ALWAYS_PREFETCH - Always prefetch next layer's experts
3. DEMAND_PRIORITY - Demand-priority queue, admit prefetch if capacity
4. DASA_ADAPTIVE - Full DASA with adaptive admission control

Metrics:
- TTFT (Time to First Token)
- Inter-token latency (p50, p95, p99)
- Tokens/sec throughput
- Expert loading latency (demand read latency)
- SSD traffic (bytes read)
- GPU idle time (simulated compute gaps)
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional
import statistics

from moe_offload.scheduler import (
    DemandPriorityScheduler,
    RequestPriority,
    RequestState,
)
from moe_offload.dasa import (
    DasaController,
    DemandForecast,
    EmpiricalInterferenceModel,
    PrefetchCandidate,
)


class PrefetchStrategy(Enum):
    NO_PREFETCH = "no_prefetch"
    ALWAYS_PREFETCH = "always_prefetch"
    DEMAND_PRIORITY = "demand_priority"
    DASA_ADAPTIVE = "dasa_adaptive"


@dataclass
class ExpertFileManager:
    """Manages synthetic expert files on disk - single concatenated file for scheduler compatibility."""
    base_path: Path
    num_layers: int
    experts_per_layer: int
    expert_size_bytes: int
    _expert_offsets: dict[tuple[int, int], int] = field(default_factory=dict)
    _file_path: Optional[Path] = None
    _created: bool = False

    def create_files(self) -> None:
        if self._created:
            return
        self.base_path.mkdir(parents=True, exist_ok=True)
        self._file_path = self.base_path / "experts.bin"

        # Create single concatenated file with all experts
        aligned_size = ((self.expert_size_bytes + 4095) // 4096) * 4096
        total_experts = self.num_layers * self.experts_per_layer
        total_size = total_experts * aligned_size

        with open(self._file_path, 'wb') as f:
            for layer in range(self.num_layers):
                for expert in range(self.experts_per_layer):
                    expert_global_idx = layer * self.experts_per_layer + expert
                    offset = expert_global_idx * aligned_size
                    self._expert_offsets[(layer, expert)] = offset
                    f.write(os.urandom(aligned_size))
        self._created = True

    def get_file_path(self) -> Path:
        return self._file_path

    def get_expert_offset(self, layer: int, expert: int) -> int:
        return self._expert_offsets[(layer, expert)]

    def get_file_size(self) -> int:
        return self.expert_size_bytes

    def cleanup(self) -> None:
        if self.base_path.exists():
            shutil.rmtree(self.base_path)


@dataclass
class BenchmarkMetrics:
    strategy: PrefetchStrategy
    total_time_s: float
    num_tokens: int
    num_demand_reads: int = 0
    num_prefetch_reads: int = 0
    num_prefetch_admitted: int = 0
    num_prefetch_deferred: int = 0
    num_prefetch_rejected: int = 0

    ttft_ms: float = 0.0
    inter_token_latencies_ms: list[float] = field(default_factory=list)
    demand_read_latencies_ms: list[float] = field(default_factory=list)
    prefetch_read_latencies_ms: list[float] = field(default_factory=list)

    tokens_per_sec: float = 0.0
    demand_bytes_read: int = 0
    prefetch_bytes_read: int = 0
    total_bytes_read: int = 0

    gpu_busy_time_s: float = 0.0
    gpu_idle_time_s: float = 0.0
    gpu_utilization: float = 0.0

    def compute_derived(self) -> None:
        if self.num_tokens > 0:
            self.tokens_per_sec = self.num_tokens / self.total_time_s
        if self.total_time_s > 0:
            self.gpu_utilization = self.gpu_busy_time_s / self.total_time_s
            self.gpu_idle_time_s = self.total_time_s - self.gpu_busy_time_s

    def p50(self, values: list[float]) -> float:
        if not values:
            return 0.0
        return statistics.median(values)

    def p95(self, values: list[float]) -> float:
        if not values:
            return 0.0
        sorted_v = sorted(values)
        idx = int(0.95 * (len(sorted_v) - 1))
        return sorted_v[idx]

    def p99(self, values: list[float]) -> float:
        if not values:
            return 0.0
        sorted_v = sorted(values)
        idx = int(0.99 * (len(sorted_v) - 1))
        return sorted_v[idx]

    def summary(self) -> dict[str, Any]:
        self.compute_derived()
        return {
            "strategy": self.strategy.value,
            "total_time_s": round(self.total_time_s, 3),
            "num_tokens": self.num_tokens,
            "num_demand_reads": self.num_demand_reads,
            "num_prefetch_reads": self.num_prefetch_reads,
            "num_prefetch_admitted": self.num_prefetch_admitted,
            "num_prefetch_deferred": self.num_prefetch_deferred,
            "num_prefetch_rejected": self.num_prefetch_rejected,
            "ttft_ms": round(self.ttft_ms, 2),
            "inter_token_p50_ms": round(self.p50(self.inter_token_latencies_ms), 2),
            "inter_token_p95_ms": round(self.p95(self.inter_token_latencies_ms), 2),
            "inter_token_p99_ms": round(self.p99(self.inter_token_latencies_ms), 2),
            "demand_read_p50_ms": round(self.p50(self.demand_read_latencies_ms), 2),
            "demand_read_p95_ms": round(self.p95(self.demand_read_latencies_ms), 2),
            "prefetch_read_p50_ms": round(self.p50(self.prefetch_read_latencies_ms), 2),
            "prefetch_read_p95_ms": round(self.p95(self.prefetch_read_latencies_ms), 2),
            "tokens_per_sec": round(self.tokens_per_sec, 2),
            "demand_bytes_mb": round(self.demand_bytes_read / 1e6, 2),
            "prefetch_bytes_mb": round(self.prefetch_bytes_read / 1e6, 2),
            "total_bytes_mb": round(self.total_bytes_read / 1e6, 2),
            "gpu_utilization_pct": round(self.gpu_utilization * 100, 1),
            "gpu_idle_time_s": round(self.gpu_idle_time_s, 3),
        }


class MockMoEModel:
    """Mock MoE model that generates expert access patterns."""

    def __init__(
        self,
        num_layers: int = 32,
        experts_per_layer: int = 8,
        top_k: int = 2,
    ):
        self.num_layers = num_layers
        self.experts_per_layer = experts_per_layer
        self.top_k = top_k
        self._expert_cache: dict[tuple[int, int], list[int]] = {}
        self._rng = random.Random(42)

    def get_experts_for_token(self, token_idx: int, layer_idx: int) -> list[int]:
        key = (token_idx, layer_idx)
        if key not in self._expert_cache:
            seed = token_idx * 1000 + layer_idx
            rng = random.Random(seed)
            experts = rng.sample(range(self.experts_per_layer), self.top_k)
            self._expert_cache[key] = experts
        return self._expert_cache[key]


class RealBenchmarkHarness:
    """Runs benchmark using actual DASA scheduler with real I/O."""

    def __init__(
        self,
        model: MockMoEModel,
        expert_files: ExpertFileManager,
        calib_model: EmpiricalInterferenceModel,
        num_tokens: int = 50,
        compute_time_per_token_ms: float = 5.0,
        max_concurrent_io: int = 4,
        max_prefetch_outstanding: int = 2,
    ):
        self.model = model
        self.expert_files = expert_files
        self.calib_model = calib_model
        self.num_tokens = num_tokens
        self.compute_time_per_token_ms = compute_time_per_token_ms
        self.max_concurrent_io = max_concurrent_io
        self.max_prefetch_outstanding = max_prefetch_outstanding
        self.expert_size = expert_files.get_file_size()

        # Use concatenated file for scheduler
        self._base_file_path = str(expert_files.get_file_path())

    async def run_strategy(self, strategy: PrefetchStrategy) -> BenchmarkMetrics:
        metrics = BenchmarkMetrics(
            strategy=strategy,
            total_time_s=0.0,
            num_tokens=0,
        )

        experts_in_gpu: set[tuple[int, int]] = set()
        demand_history: list[float] = []

        scheduler = DemandPriorityScheduler(
            model=self.calib_model,
            file_path=self._base_file_path,
            max_outstanding=self.max_concurrent_io,
            max_prefetch_outstanding=self.max_prefetch_outstanding,
            max_workers=4,
            baseline_demand_p95_ms=7.1,
            max_demand_slowdown=1.25,
        )

        await scheduler.start()

        try:
            start_time = time.time()

            for token_idx in range(self.num_tokens):
                token_generation_start = time.time()

                required_experts = []
                for layer_idx in range(self.model.num_layers):
                    experts = self.model.get_experts_for_token(token_idx, layer_idx)
                    for expert_idx in experts:
                        required_experts.append((layer_idx, expert_idx))

                demand_contexts = []
                for layer_idx, expert_idx in required_experts:
                    if (layer_idx, expert_idx) not in experts_in_gpu:
                        file_size = self.expert_files.get_file_size()
                        offset = self.expert_files.get_expert_offset(layer_idx, expert_idx)

                        ctx = await scheduler.submit_demand(
                            offset_bytes=offset,
                            size_bytes=file_size,
                            service_budget_ms=14.2,
                        )
                        demand_contexts.append((ctx, layer_idx, expert_idx, file_size))

                demand_latencies = []
                for ctx, layer_idx, expert_idx, file_size in demand_contexts:
                    completed = await scheduler.wait_for_completion(ctx.request_id, timeout=30.0)
                    if completed and completed.state == RequestState.COMPLETED:
                        latency = completed.latency_ms
                        demand_latencies.append(latency)
                        metrics.demand_read_latencies_ms.append(latency)
                        metrics.num_demand_reads += 1
                        metrics.demand_bytes_read += file_size
                        experts_in_gpu.add((layer_idx, expert_idx))
                        demand_history.append(latency)
                    else:
                        print(f"  WARNING: Demand read failed for layer {layer_idx}, expert {expert_idx}")

                prefetch_contexts = []  # Track prefetch contexts to wait for completion

                if strategy != PrefetchStrategy.NO_PREFETCH and token_idx < self.num_tokens - 1:
                    next_token_experts = {}
                    for layer_idx in range(self.model.num_layers):
                        experts = self.model.get_experts_for_token(token_idx + 1, layer_idx)
                        next_token_experts[layer_idx] = experts

                    for layer_idx, expert_idx in required_experts:
                        next_layer = (layer_idx + 1) % self.model.num_layers
                        next_experts = next_token_experts.get(next_layer, [])

                        for next_expert in next_experts:
                            if (next_layer, next_expert) not in experts_in_gpu:
                                file_size = self.expert_files.get_file_size()
                                offset = self.expert_files.get_expert_offset(next_layer, next_expert)

                                # Predicted transfer time (used by all strategies that prefetch)
                                predicted_transfer = file_size / (1.927 * 1e9) * 1000

                                should_prefetch = False
                                admission_action = "REJECT"

                                if strategy == PrefetchStrategy.ALWAYS_PREFETCH:
                                    should_prefetch = True
                                    admission_action = "ADMIT"

                                elif strategy == PrefetchStrategy.DEMAND_PRIORITY:
                                    if scheduler.outstanding.can_admit_prefetch():
                                        should_prefetch = True
                                        admission_action = "ADMIT"
                                    else:
                                        admission_action = "REJECT"

                                elif strategy == PrefetchStrategy.DASA_ADAPTIVE:
                                    if demand_history:
                                        recent_p95 = statistics.median(demand_history[-10:]) * 1.5 if len(demand_history) >= 5 else 10.0
                                    else:
                                        recent_p95 = 10.0

                                    # Use calibrated arrival offset (5ms or 10ms) for DASA lookup
                                    # The calibration has cells for prefetch_arrival_offset_ms = 5.0 and 10.0
                                    # We submit at 5ms offset (first calibrated cell) for best chance of admission
                                    calibrated_offset_ms = 5.0

                                    demand_forecast = DemandForecast(
                                        demand_id=f"D{token_idx}_{layer_idx}",
                                        arrival_ms=0.0,
                                        baseline_service_p95_ms=7.1,
                                        service_budget_ms=14.2,
                                    )

                                    candidate = PrefetchCandidate(
                                        candidate_id=f"P{token_idx}_{next_layer}_{next_expert}",
                                        size_bytes=file_size,
                                        submit_ms=calibrated_offset_ms,
                                        predicted_transfer_ms=predicted_transfer,
                                        expected_stall_avoided_ms=self.compute_time_per_token_ms,
                                        latest_useful_ms=self.compute_time_per_token_ms * 2,
                                        cache_eviction_cost_ms=2.0,
                                    )

                                    decision = scheduler.dasa_controller.decide(demand_forecast, candidate)
                                    if decision.action == "ADMIT":
                                        should_prefetch = True
                                        admission_action = "ADMIT"
                                    elif decision.action == "DEFER":
                                        should_prefetch = True
                                        admission_action = "DEFER"
                                    else:
                                        admission_action = "REJECT"

                                if should_prefetch:
                                    # Force admission for ALWAYS_PREFETCH, DEMAND_PRIORITY, and DASA_ADAPTIVE (when decision was ADMIT)
                                    force_admit = (strategy == PrefetchStrategy.ALWAYS_PREFETCH or
                                                   strategy == PrefetchStrategy.DEMAND_PRIORITY or
                                                   (strategy == PrefetchStrategy.DASA_ADAPTIVE and admission_action == "ADMIT"))

                                    prefetch_ctx = await scheduler.submit_prefetch(
                                        offset_bytes=offset,
                                        size_bytes=file_size,
                                        demand_forecast=DemandForecast(
                                            demand_id=f"D{token_idx}_{layer_idx}",
                                            arrival_ms=0.0,
                                            baseline_service_p95_ms=7.1,
                                            service_budget_ms=14.2,
                                        ),
                                        predicted_transfer_ms=predicted_transfer,
                                        expected_stall_avoided_ms=self.compute_time_per_token_ms,
                                        latest_useful_ms=self.compute_time_per_token_ms * 2,
                                        force_admit=force_admit,
                                    )

                                    if admission_action == "ADMIT":
                                        metrics.num_prefetch_admitted += 1
                                    elif admission_action == "DEFER":
                                        metrics.num_prefetch_deferred += 1

                                    # Track this prefetch context to wait for completion
                                    prefetch_contexts.append((prefetch_ctx, file_size, next_layer, next_expert))
                                else:
                                    metrics.num_prefetch_rejected += 1

                # Wait for all prefetch reads to complete before next token
                for prefetch_ctx, file_size, layer_idx, expert_idx in prefetch_contexts:
                    completed = await scheduler.wait_for_completion(prefetch_ctx.request_id, timeout=30.0)
                    if completed and completed.state == RequestState.COMPLETED:
                        latency = completed.latency_ms
                        metrics.prefetch_read_latencies_ms.append(latency)
                        metrics.num_prefetch_reads += 1
                        metrics.prefetch_bytes_read += file_size
                        experts_in_gpu.add((layer_idx, expert_idx))
                    # Note: deferred/rejected prefetches may not complete

                await asyncio.sleep(self.compute_time_per_token_ms / 1000)
                metrics.gpu_busy_time_s += self.compute_time_per_token_ms / 1000

                token_end = time.time()
                token_latency_ms = (token_end - token_generation_start) * 1000

                if token_idx == 0:
                    metrics.ttft_ms = token_latency_ms
                else:
                    metrics.inter_token_latencies_ms.append(token_latency_ms)

                metrics.num_tokens += 1

                if (token_idx + 1) % 10 == 0:
                    print(f"  Token {token_idx + 1}/{self.num_tokens} completed")

            end_time = time.time()
            metrics.total_time_s = end_time - start_time
            metrics.total_bytes_read = metrics.demand_bytes_read + metrics.prefetch_bytes_read

        finally:
            await scheduler.stop()

        return metrics


def create_calibration_file(expert_size_bytes: int) -> Path:
    """Create a calibration file with realistic contention factors based on paper's Experiment 3.

    Contention factor γ(V) varies with payload size:
    - 256KB: 1.71x
    - 1MB: ~1.8x
    - 10MB: ~1.9x
    - 198MB (Mixtral expert): 2.00x
    """
    import tempfile
    # Calculate expected transfer time for this expert size
    # Bandwidth ~1.927 GB/s, so transfer_ms = size / (1.927 * 1e9) * 1000
    transfer_ms = expert_size_bytes / (1.927 * 1e9) * 1000

    # Interpolate contention factor based on payload size (from paper's Figure 9 / Table)
    expert_size_mb = expert_size_bytes / (1024 * 1024)
    if expert_size_mb <= 0.25:
        contention = 1.71
    elif expert_size_mb <= 1:
        contention = 1.75
    elif expert_size_mb <= 10:
        contention = 1.85
    elif expert_size_mb <= 50:
        contention = 1.92
    elif expert_size_mb <= 100:
        contention = 1.96
    else:
        contention = 2.00

    mixed_time_ms = transfer_ms * contention

    calib_data = {
        "complete": True,
        "pairs": [
            {
                "config": {
                    "prefetch_size_bytes": expert_size_bytes,
                    "prefetch_arrival_offset_ms": 5.0,
                },
                "conditions": {
                    "demand_only": {"requests": [{"service_time_ms": 7.0, "request_type": "demand"}]},
                    "mixed": {
                        "requests": [
                            {"service_time_ms": 7.0, "request_type": "demand"},
                            {"service_time_ms": mixed_time_ms, "request_type": "prefetch"},
                        ]
                    },
                },
            },
            {
                "config": {
                    "prefetch_size_bytes": expert_size_bytes,
                    "prefetch_arrival_offset_ms": 10.0,
                },
                "conditions": {
                    "demand_only": {"requests": [{"service_time_ms": 7.0, "request_type": "demand"}]},
                    "mixed": {
                        "requests": [
                            {"service_time_ms": 7.5, "request_type": "demand"},
                            {"service_time_ms": mixed_time_ms * 0.9, "request_type": "prefetch"},
                        ]
                    },
                },
            },
        ],
    }
    calib_path = Path(tempfile.mkdtemp()) / "bench_calib.json"
    calib_path.write_text(json.dumps(calib_data))
    return calib_path


async def run_real_benchmarks(
    num_tokens: int = 50,
    num_layers: int = 4,
    experts_per_layer: int = 4,
    top_k: int = 2,
    expert_size_mb: float = 64.0,
    compute_time_per_token_ms: float = 5.0,
) -> dict[str, BenchmarkMetrics]:
    """Run benchmarks with real I/O."""

    expert_size_bytes = int(expert_size_mb * 1024 * 1024)
    calib_path = create_calibration_file(expert_size_bytes)
    calib_model = EmpiricalInterferenceModel.from_experiment3_json(calib_path)

    model = MockMoEModel(
        num_layers=num_layers,
        experts_per_layer=experts_per_layer,
        top_k=top_k,
    )

    expert_size_bytes = int(expert_size_mb * 1024 * 1024)
    expert_files = ExpertFileManager(
        base_path=Path(tempfile.gettempdir()) / "moe_experts_bench",
        num_layers=num_layers,
        experts_per_layer=experts_per_layer,
        expert_size_bytes=expert_size_bytes,
    )

    print(f"Creating {num_layers * experts_per_layer} expert files ({expert_size_mb}MB each)...")
    expert_files.create_files()
    print("Expert files created.")

    harness = RealBenchmarkHarness(
        model=model,
        expert_files=expert_files,
        calib_model=calib_model,
        num_tokens=num_tokens,
        compute_time_per_token_ms=compute_time_per_token_ms,
    )

    strategies = [
        PrefetchStrategy.NO_PREFETCH,
        PrefetchStrategy.ALWAYS_PREFETCH,
        PrefetchStrategy.DEMAND_PRIORITY,
        PrefetchStrategy.DASA_ADAPTIVE,
    ]

    results = {}
    for strategy in strategies:
        print(f"\nRunning {strategy.value} with real I/O...")
        try:
            metrics = await harness.run_strategy(strategy)
            results[strategy.value] = metrics
            print(f"  Completed: {metrics.tokens_per_sec:.2f} tok/s, TTFT={metrics.ttft_ms:.1f}ms")
        except Exception as e:
            print(f"  FAILED: {e}")
            import traceback
            traceback.print_exc()

    expert_files.cleanup()
    print("\nExpert files cleaned up.")

    return results


def print_comparison(results: dict[str, BenchmarkMetrics]) -> None:
    print("\n" + "=" * 100)
    print("REAL I/O PREFETCH STRATEGY COMPARISON")
    print("=" * 100)

    print(f"{'Metric':<30} {'No Prefetch':>15} {'Always Prefetch':>17} {'Demand Priority':>17} {'DASA Adaptive':>15}")
    print("-" * 100)

    rows = [
        ["TTFT (ms)", "ttft_ms"],
        ["Inter-token p50 (ms)", "inter_token_p50_ms"],
        ["Inter-token p95 (ms)", "inter_token_p95_ms"],
        ["Inter-token p99 (ms)", "inter_token_p99_ms"],
        ["Demand read p50 (ms)", "demand_read_p50_ms"],
        ["Demand read p95 (ms)", "demand_read_p95_ms"],
        ["Tokens/sec", "tokens_per_sec"],
        ["Demand reads", "num_demand_reads"],
        ["Prefetch reads", "num_prefetch_reads"],
        ["Prefetch admitted", "num_prefetch_admitted"],
        ["Prefetch deferred", "num_prefetch_deferred"],
        ["Prefetch rejected", "num_prefetch_rejected"],
        ["Demand data (MB)", "demand_bytes_mb"],
        ["Prefetch data (MB)", "prefetch_bytes_mb"],
        ["Total data (MB)", "total_bytes_mb"],
        ["GPU util (%)", "gpu_utilization_pct"],
        ["GPU idle (s)", "gpu_idle_time_s"],
    ]

    for label, key in rows:
        vals = []
        for s in ["no_prefetch", "always_prefetch", "demand_priority", "dasa_adaptive"]:
            if s in results:
                vals.append(results[s].summary()[key])
            else:
                vals.append("N/A")
        print(f"{label:<30} {vals[0]:>15} {vals[1]:>17} {vals[2]:>17} {vals[3]:>15}")

    print("=" * 100)


if __name__ == "__main__":
    import asyncio
    results = asyncio.run(run_real_benchmarks(num_tokens=10, num_layers=4, experts_per_layer=4, expert_size_mb=32.0))
    print_comparison(results)