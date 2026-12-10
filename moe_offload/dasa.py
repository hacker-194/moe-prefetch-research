"""DASA policy prototype driven by empirical Experiment 3 measurements.

This is a conservative decision helper, not an asynchronous storage scheduler.
It only supports exact prefetch sizes/arrival offsets present in the calibration
file. The empirical p95 of observed preadv service-time ratios is used as a
risk guard; it is not a device-latency model or a statistically validated UCB.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import random
from pathlib import Path
from typing import Any


def _percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot compute percentile of empty data")
    if len(ordered) == 1:
        return ordered[0]
    x = (len(ordered) - 1) * p
    lo = int(x)
    hi = min(lo + 1, len(ordered) - 1)
    frac = x - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def _bootstrap_median_ci(values: list[float], seed: int, draws: int = 3000) -> tuple[float, float]:
    if len(values) < 2:
        return (values[0], values[0])
    rng = random.Random(seed)
    stats = []
    for _ in range(draws):
        sample = [rng.choice(values) for _ in values]
        stats.append(_percentile(sample, 0.5))
    return _percentile(stats, 0.025), _percentile(stats, 0.975)


@dataclass(frozen=True)
class InterferenceCell:
    size_bytes: int
    arrival_offset_ms: float
    n: int
    median_ratio: float
    p95_ratio: float
    median_ci_low: float
    median_ci_high: float
    baseline_demand_service_p95_ms: float


@dataclass(frozen=True)
class DemandForecast:
    demand_id: str
    arrival_ms: float
    service_budget_ms: float
    baseline_service_p95_ms: float


@dataclass(frozen=True)
class PrefetchCandidate:
    candidate_id: str
    size_bytes: int
    submit_ms: float
    predicted_transfer_ms: float
    expected_stall_avoided_ms: float
    latest_useful_ms: float
    cache_eviction_cost_ms: float = 0.0


@dataclass
class DasaDecision:
    candidate_id: str
    action: str
    submit_at_ms: float | None
    predicted_ratio_p95: float | None
    predicted_demand_service_p95_ms: float | None
    estimated_interference_cost_ms: float | None
    estimated_net_benefit_ms: float | None
    reason: str
    calibration_cell: dict[str, Any] | None = None


class EmpiricalInterferenceModel:
    """Exact-cell lookup model derived from paired Experiment 3 raw records."""

    def __init__(self, cells: dict[tuple[int, float], InterferenceCell], source: str):
        self.cells = cells
        self.source = source

    @classmethod
    def from_experiment3_json(cls, path: str | Path) -> "EmpiricalInterferenceModel":
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("complete") is not True:
            raise ValueError("Experiment 3 calibration dataset must be complete")
        groups: dict[tuple[int, float], list[float]] = {}
        baselines: list[float] = []
        for pair in data.get("pairs", []):
            config = pair["config"]
            key = (int(config["prefetch_size_bytes"]), float(config["prefetch_arrival_offset_ms"]))
            baseline = pair["conditions"]["demand_only"]["requests"][0]
            mixed_demand = next(r for r in pair["conditions"]["mixed"]["requests"] if r["request_type"] == "demand")
            base_ms = float(baseline["service_time_ms"])
            ratio = float(mixed_demand["service_time_ms"]) / max(base_ms, 1e-12)
            groups.setdefault(key, []).append(ratio)
            baselines.append(base_ms)
        if not groups or not baselines:
            raise ValueError("Experiment 3 dataset contains no paired data")
        baseline_p95 = _percentile(baselines, 0.95)
        cells: dict[tuple[int, float], InterferenceCell] = {}
        for (size, offset), ratios in groups.items():
            seed = size ^ int((offset + 20) * 1000)
            lo, hi = _bootstrap_median_ci(ratios, seed)
            cells[(size, offset)] = InterferenceCell(
                size_bytes=size, arrival_offset_ms=offset, n=len(ratios),
                median_ratio=_percentile(ratios, 0.5), p95_ratio=_percentile(ratios, 0.95),
                median_ci_low=lo, median_ci_high=hi,
                baseline_demand_service_p95_ms=baseline_p95,
            )
        return cls(cells, str(path))

    def lookup(self, size_bytes: int, arrival_offset_ms: float) -> InterferenceCell | None:
        # Deliberately no interpolation/extrapolation: the current calibration
        # is sparse and single-device. Unknown cells must fail closed.
        return self.cells.get((int(size_bytes), float(arrival_offset_ms)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "method": "exact-cell empirical summary from Experiment 3 paired preadv service times",
            "warning": "single Lexar NVMe, synthetic workload; p95 is empirical, not a predictive guarantee or device-only latency; multiplying marginal p95 values is a heuristic screen, not a joint p95 estimate",
            "cells": [asdict(v) for _, v in sorted(self.cells.items())],
        }


class DasaController:
    """Conservative policy prototype: admit, defer to +5 ms, or reject."""

    def __init__(self, model: EmpiricalInterferenceModel, max_demand_slowdown: float = 1.25,
                 defer_offset_ms: float = 5.0, deferral_guard_ms: float = 0.0):
        if max_demand_slowdown < 1.0:
            raise ValueError("max_demand_slowdown must be >= 1")
        self.model = model
        self.max_demand_slowdown = max_demand_slowdown
        self.defer_offset_ms = defer_offset_ms
        self.deferral_guard_ms = deferral_guard_ms

    def decide(self, demand: DemandForecast, candidate: PrefetchCandidate) -> DasaDecision:
        offset = candidate.submit_ms - demand.arrival_ms
        cell = self.model.lookup(candidate.size_bytes, offset)
        if cell is None:
            return DasaDecision(candidate.candidate_id, "REJECT", None, None, None, None, None,
                                f"No exact calibration for size={candidate.size_bytes} offset={offset:g} ms; fail closed")
        predicted_ratio = cell.p95_ratio
        predicted_demand = demand.baseline_service_p95_ms * predicted_ratio
        interference_cost = max(0.0, predicted_demand - demand.baseline_service_p95_ms)
        transfer_cost = candidate.predicted_transfer_ms
        net_benefit = candidate.expected_stall_avoided_ms - interference_cost - transfer_cost - candidate.cache_eviction_cost_ms
        cell_dict = asdict(cell)
        within_budget = predicted_ratio <= self.max_demand_slowdown and predicted_demand <= demand.service_budget_ms
        timely = candidate.submit_ms + transfer_cost <= candidate.latest_useful_ms
        if within_budget and timely and net_benefit > 0:
            return DasaDecision(candidate.candidate_id, "ADMIT", candidate.submit_ms, predicted_ratio,
                                predicted_demand, interference_cost, net_benefit,
                                "Empirical p95 risk is within demand budget and estimated net benefit is positive", cell_dict)

        # Try a measured low-risk deferral point. This is a policy suggestion,
        # not an asynchronous queue operation and assumes the demand has cleared.
        deferred_submit = demand.arrival_ms + self.defer_offset_ms + self.deferral_guard_ms
        deferred_offset = deferred_submit - demand.arrival_ms
        deferred_cell = self.model.lookup(candidate.size_bytes, deferred_offset)
        if deferred_cell is not None:
            deferred_ratio = deferred_cell.p95_ratio
            deferred_demand = demand.baseline_service_p95_ms * deferred_ratio
            deferred_interference = max(0.0, deferred_demand - demand.baseline_service_p95_ms)
            deferred_net = (candidate.expected_stall_avoided_ms - transfer_cost -
                            candidate.cache_eviction_cost_ms - deferred_interference)
            deferred_timely = deferred_submit + transfer_cost <= candidate.latest_useful_ms
            deferred_safe = deferred_ratio <= self.max_demand_slowdown and deferred_demand <= demand.service_budget_ms
            if deferred_safe and deferred_timely and deferred_net > 0:
                return DasaDecision(candidate.candidate_id, "DEFER", deferred_submit, deferred_ratio,
                                    deferred_demand, deferred_interference, deferred_net,
                                    "Current submission is unsafe/unprofitable; defer to the calibrated +5 ms arrival-offset cell relative to demand start", asdict(deferred_cell))
        return DasaDecision(candidate.candidate_id, "REJECT", None, predicted_ratio, predicted_demand,
                            interference_cost, net_benefit,
                            "No calibrated safe and timely admission/defer point satisfies demand budget and net-benefit rule", cell_dict)
