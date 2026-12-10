"""Benchmark harness for comparing MoE expert prefetch strategies.

Compares four strategies:
1. NO_PREFETCH - Demand reads only, no prefetching
2. ALWAYS_PREFETCH - Prefetch next expert unconditionally
3. DEMAND_PRIORITY - Demand-priority queue, admit all prefetch that fits
4. DASA_ADAPTIVE - DASA with adaptive admission control (default)

Metrics collected:
- TTFT (Time to First Token)
- Inter-token latency (p50, p95, p99)
- Tokens/sec throughput
- Expert loading latency (demand read latency)
- SSD traffic (bytes read)
- GPU idle time (simulated compute gaps)
"""
from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any
import statistics


class PrefetchStrategy(Enum):
    NO_PREFETCH = "no_prefetch"
    ALWAYS_PREFETCH = "always_prefetch"
    DEMAND_PRIORITY = "demand_priority"
    DASA_ADAPTIVE = "dasa_adaptive"


@dataclass
class ExpertLoadEvent:
    """Records a single expert load event."""
    layer_idx: int
    expert_idx: int
    size_bytes: int
    is_prefetch: bool
    submit_time_s: float
    start_time_s: float
    completion_time_s: float
    latency_ms: float
    queue_wait_ms: float


@dataclass
class TokenGenerationEvent:
    """Records a single token generation."""
    token_idx: int
    start_time_s: float
    end_time_s: float
    latency_ms: float
    required_experts: list[tuple[int, int]]


@dataclass
class BenchmarkMetrics:
    """Aggregated benchmark metrics."""
    strategy: PrefetchStrategy
    total_time_s: float
    num_tokens: int
    num_demand_reads: int
    num_prefetch_reads: int
    num_prefetch_admitted: int
    num_prefetch_deferred: int
    num_prefetch_rejected: int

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
        expert_size_mb: float = 198.18,
    ):
        self.num_layers = num_layers
        self.experts_per_layer = experts_per_layer
        self.top_k = top_k
        self.expert_size_bytes = int(expert_size_mb * 1024 * 1024)
        self._expert_cache: dict[tuple[int, int], int] = {}
        self._rng = random.Random(42)

    def get_experts_for_token(self, token_idx: int, layer_idx: int) -> list[int]:
        key = (token_idx, layer_idx)
        if key not in self._expert_cache:
            seed = token_idx * 1000 + layer_idx
            rng = random.Random(seed)
            experts = rng.sample(range(self.experts_per_layer), self.top_k)
            self._expert_cache[key] = experts
        return self._expert_cache[key]

    def get_expert_offset(self, layer_idx: int, expert_idx: int) -> int:
        expert_global_idx = layer_idx * self.experts_per_layer + expert_idx
        return expert_global_idx * self.expert_size_bytes


class MockSSD:
    """Mock SSD with configurable latency and bandwidth."""

    def __init__(
        self,
        base_latency_ms: float = 0.1,
        bandwidth_gbps: float = 1.927,
        contention_factor: float = 2.0,
    ):
        self.base_latency_ms = base_latency_ms
        self.bandwidth_gbps = bandwidth_gbps
        self.contention_factor = contention_factor
        self.bytes_read = 0
        self._rng = random.Random(12345)

    def read_latency_ms(self, size_bytes: int, concurrent_reads: int = 1) -> float:
        transfer_ms = (size_bytes / 1e9) * 1000 / self.bandwidth_gbps
        latency = self.base_latency_ms + transfer_ms
        if concurrent_reads > 1:
            latency *= self.contention_factor
        latency *= self._rng.uniform(0.95, 1.05)
        self.bytes_read += size_bytes
        return latency


class BenchmarkHarness:
    """Runs benchmark comparing different prefetch strategies."""

    def __init__(
        self,
        model: MockMoEModel,
        ssd: MockSSD,
        num_tokens: int = 100,
        compute_time_per_token_ms: float = 5.0,
        max_concurrent_io: int = 4,
    ):
        self.model = model
        self.ssd = ssd
        self.num_tokens = num_tokens
        self.compute_time_per_token_ms = compute_time_per_token_ms
        self.max_concurrent_io = max_concurrent_io

    async def run_strategy(self, strategy: PrefetchStrategy) -> BenchmarkMetrics:
        metrics = BenchmarkMetrics(
            strategy=strategy,
            total_time_s=0.0,
            num_tokens=0,
            num_demand_reads=0,
            num_prefetch_reads=0,
            num_prefetch_admitted=0,
            num_prefetch_deferred=0,
            num_prefetch_rejected=0,
        )

        expert_in_cache: set[tuple[int, int]] = set()

        start_time = time.time()

        for token_idx in range(self.num_tokens):
            token_generation_start = time.time()

            required_experts = []
            for layer_idx in range(self.model.num_layers):
                experts = self.model.get_experts_for_token(token_idx, layer_idx)
                for expert_idx in experts:
                    required_experts.append((layer_idx, expert_idx))

            demand_events = []
            for layer_idx, expert_idx in required_experts:
                if (layer_idx, expert_idx) not in expert_in_cache:
                    size = self.model.expert_size_bytes
                    concurrent = len(demand_events) + 1
                    latency_ms = self.ssd.read_latency_ms(size, concurrent)

                    if strategy == PrefetchStrategy.NO_PREFETCH:
                        await asyncio.sleep(latency_ms / 1000)
                        expert_in_cache.add((layer_idx, expert_idx))

                    elif strategy == PrefetchStrategy.ALWAYS_PREFETCH:
                        await asyncio.sleep(latency_ms / 1000)
                        expert_in_cache.add((layer_idx, expert_idx))

                        next_layer = (layer_idx + 1) % self.model.num_layers
                        next_experts = self.model.get_experts_for_token(
                            token_idx + 1 if token_idx + 1 < self.num_tokens else 0, next_layer
                        )
                        for next_expert in next_experts:
                            if (next_layer, next_expert) not in expert_in_cache:
                                next_size = self.model.expert_size_bytes
                                prefetch_latency = self.ssd.read_latency_ms(next_size, concurrent + 1)
                                await asyncio.sleep(prefetch_latency / 1000)
                                expert_in_cache.add((next_layer, next_expert))
                                metrics.num_prefetch_reads += 1
                                metrics.num_prefetch_admitted += 1
                                metrics.prefetch_bytes_read += next_size
                                metrics.prefetch_read_latencies_ms.append(prefetch_latency)

                    elif strategy == PrefetchStrategy.DEMAND_PRIORITY:
                        await asyncio.sleep(latency_ms / 1000)
                        expert_in_cache.add((layer_idx, expert_idx))

                        next_layer = (layer_idx + 1) % self.model.num_layers
                        next_experts = self.model.get_experts_for_token(
                            token_idx + 1 if token_idx + 1 < self.num_tokens else 0, next_layer
                        )
                        for next_expert in next_experts:
                            if (next_layer, next_expert) not in expert_in_cache and len(demand_events) < self.max_concurrent_io:
                                next_size = self.model.expert_size_bytes
                                prefetch_latency = self.ssd.read_latency_ms(next_size, concurrent + 1)
                                await asyncio.sleep(prefetch_latency / 1000)
                                expert_in_cache.add((next_layer, next_expert))
                                metrics.num_prefetch_reads += 1
                                metrics.num_prefetch_admitted += 1
                                metrics.prefetch_bytes_read += next_size
                                metrics.prefetch_read_latencies_ms.append(prefetch_latency)
                            elif (next_layer, next_expert) not in expert_in_cache:
                                metrics.num_prefetch_rejected += 1

                    elif strategy == PrefetchStrategy.DASA_ADAPTIVE:
                        recent_demand = metrics.demand_read_latencies_ms[-10:] if metrics.demand_read_latencies_ms else [5.0]
                        recent_p95 = statistics.median(recent_demand) * 1.5
                        threshold = 10.0

                        await asyncio.sleep(latency_ms / 1000)
                        expert_in_cache.add((layer_idx, expert_idx))
                        metrics.demand_read_latencies_ms.append(latency_ms)

                        next_layer = (layer_idx + 1) % self.model.num_layers
                        next_experts = self.model.get_experts_for_token(
                            token_idx + 1 if token_idx + 1 < self.num_tokens else 0, next_layer
                        )
                        for next_expert in next_experts:
                            if (next_layer, next_expert) not in expert_in_cache:
                                predicted_latency = self.ssd.read_latency_ms(self.model.expert_size_bytes, concurrent + 1)
                                if recent_p95 < threshold and predicted_latency < 50.0:
                                    prefetch_latency = self.ssd.read_latency_ms(self.model.expert_size_bytes, concurrent + 1)
                                    await asyncio.sleep(prefetch_latency / 1000)
                                    expert_in_cache.add((next_layer, next_expert))
                                    metrics.num_prefetch_reads += 1
                                    metrics.num_prefetch_admitted += 1
                                    metrics.prefetch_bytes_read += self.model.expert_size_bytes
                                    metrics.prefetch_read_latencies_ms.append(prefetch_latency)
                                else:
                                    metrics.num_prefetch_rejected += 1

                    metrics.num_demand_reads += 1
                    metrics.demand_bytes_read += size
                    metrics.demand_read_latencies_ms.append(latency_ms)

            compute_ms = self.compute_time_per_token_ms
            await asyncio.sleep(compute_ms / 1000)
            metrics.gpu_busy_time_s += compute_ms / 1000

            token_end = time.time()
            token_latency_ms = (token_end - token_generation_start) * 1000

            if token_idx == 0:
                metrics.ttft_ms = token_latency_ms
            else:
                metrics.inter_token_latencies_ms.append(token_latency_ms)

            metrics.num_tokens += 1

        end_time = time.time()
        metrics.total_time_s = end_time - start_time
        metrics.total_bytes_read = metrics.demand_bytes_read + metrics.prefetch_bytes_read

        return metrics


async def run_benchmarks(
    num_tokens: int = 100,
    num_layers: int = 32,
    experts_per_layer: int = 8,
    top_k: int = 2,
    expert_size_mb: float = 198.18,
    compute_time_per_token_ms: float = 5.0,
) -> dict[str, BenchmarkMetrics]:
    model = MockMoEModel(
        num_layers=num_layers,
        experts_per_layer=experts_per_layer,
        top_k=top_k,
        expert_size_mb=expert_size_mb,
    )
    ssd = MockSSD()
    harness = BenchmarkHarness(
        model=model,
        ssd=ssd,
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
        print(f"Running {strategy.value}...")
        metrics = await harness.run_strategy(strategy)
        results[strategy.value] = metrics
        print(f"  Completed: {metrics.tokens_per_sec:.1f} tok/s, TTFT={metrics.ttft_ms:.1f}ms")

    return results


def print_comparison(results: dict[str, BenchmarkMetrics]) -> None:
    print("\n" + "=" * 100)
    print("PREFETCH STRATEGY COMPARISON")
    print("=" * 100)

    headers = ["Metric", "No Prefetch", "Always Prefetch", "Demand Priority", "DASA Adaptive"]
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
        ["Prefetch rejected", "num_prefetch_rejected"],
        ["Demand data (MB)", "demand_bytes_mb"],
        ["Prefetch data (MB)", "prefetch_bytes_mb"],
        ["Total data (MB)", "total_bytes_mb"],
        ["GPU util (%)", "gpu_utilization_pct"],
        ["GPU idle (s)", "gpu_idle_time_s"],
    ]

    print(f"{'Metric':<30} {'No Prefetch':>15} {'Always Prefetch':>17} {'Demand Priority':>17} {'DASA Adaptive':>15}")
    print("-" * 100)

    for label, key in rows:
        vals = [results[s].summary()[key] for s in ["no_prefetch", "always_prefetch", "demand_priority", "dasa_adaptive"]]
        print(f"{label:<30} {vals[0]:>15} {vals[1]:>17} {vals[2]:>17} {vals[3]:>15}")

    print("=" * 100)


if __name__ == "__main__":
    import asyncio
    results = asyncio.run(run_benchmarks(num_tokens=50))
    print_comparison(results)