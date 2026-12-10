"""Measurement-guided contention model for SSD-resident MoE analysis.

The stored contention curve contains wall-clock completion times for TWO equal-sized
concurrent reads.  The model therefore uses that pair-completion time directly.  It never
uses aggregate two-stream throughput as though it were the rate of one stream.

This package is an analytical planning tool.  It does not issue asynchronous prefetch I/O,
run model inference, or guarantee an observed system crossover.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any


class CalibrationRangeError(ValueError):
    """Raised when a request is below the smallest measured pair payload."""


@dataclass(frozen=True)
class MoEModel:
    """One MoE layer's geometry, expressed in parameter counts."""

    name: str
    layers: int
    experts_per_layer: int
    top_k: int
    expert_params: int
    bits_per_param: float = 4.5
    attention_params: int = 0
    shared_per_layer: int = 0

    @classmethod
    def from_json(cls, path: str | Path) -> "MoEModel":
        source = Path(path)
        data = json.loads(source.read_text(encoding="utf-8"))
        model = data.get("model", data)
        return cls(
            name=str(data.get("name", source.stem)),
            layers=int(model["layers"]),
            experts_per_layer=int(model["experts_per_layer"]),
            top_k=int(model["top_k"]),
            expert_params=int(model["expert_params"]),
            bits_per_param=float(model.get("bits_per_param", 4.5)),
            attention_params=int(model.get("attention_params", 0)),
            shared_per_layer=int(model.get("shared_per_layer", 0)),
        )

    def __post_init__(self) -> None:
        if self.layers <= 0 or self.experts_per_layer <= 0:
            raise ValueError("layers and experts_per_layer must be positive")
        if not 1 <= self.top_k <= self.experts_per_layer:
            raise ValueError("top_k must be in [1, experts_per_layer]")
        if self.expert_params <= 0 or self.bits_per_param <= 0:
            raise ValueError("expert_params and bits_per_param must be positive")
        if self.attention_params < 0 or self.shared_per_layer < 0:
            raise ValueError("attention/shared parameter counts cannot be negative")

    @property
    def expert_bytes(self) -> float:
        """Quantized payload of one expert, ignoring container/metadata overhead."""
        return self.expert_params * self.bits_per_param / 8.0

    @property
    def shared_and_attention_params_per_layer(self) -> float:
        return self.shared_per_layer + self.attention_params / self.layers

    @property
    def active_params_per_token(self) -> float:
        """Arithmetic work proxy per token for one layer."""
        return self.top_k * self.expert_params + self.shared_and_attention_params_per_layer

    def unique_experts(self, batch: int) -> float:
        """Expected distinct experts under independent uniform top-k routing.

        For each expert, the probability of not being selected by one token is
        ``1-k/E``.  Independence across B tokens gives the expected number touched.
        """
        if batch <= 0:
            raise ValueError("batch must be positive")
        if self.top_k == self.experts_per_layer:
            return float(self.experts_per_layer)
        untouched = math.exp(batch * math.log1p(-self.top_k / self.experts_per_layer))
        return self.experts_per_layer * (1.0 - untouched)

    def payload_bytes(self, batch: int) -> float:
        """Unique expert bytes fetched for one layer with an empty expert cache."""
        return self.unique_experts(batch) * self.expert_bytes

    def streamed_weight_bytes(self, batch: int) -> float:
        """Layer weights moved through HBM in the simplified reference roofline."""
        params = (
            self.unique_experts(batch) * self.expert_params
            + self.shared_and_attention_params_per_layer
        )
        return params * self.bits_per_param / 8.0


@dataclass(frozen=True)
class ReadPoint:
    payload_bytes: int
    solo_ms: float
    pair_ms: float

    @property
    def inflation(self) -> float:
        return self.pair_ms / self.solo_ms

    @property
    def group_window_equivalent_gbps(self) -> float:
        """One read payload divided by pair makespan; not an individual stream rate."""
        return self.payload_bytes / (self.pair_ms / 1000.0) / 1e9

    @property
    def aggregate_pair_gbps(self) -> float:
        """Total bytes from both reads divided by pair group-completion time."""
        return 2.0 * self.group_window_equivalent_gbps

    @property
    def aggregate_gain_over_solo(self) -> float:
        """Dimensionless aggregate throughput gain relative to one solo read."""
        return 2.0 * self.solo_ms / self.pair_ms


@dataclass(frozen=True)
class PairTiming:
    completion_ms: float
    extrapolated_high: bool
    payload_bytes_per_stream: float


@dataclass(frozen=True)
class ContentionCurve:
    """Measured pair-completion curve with deliberately bounded interpolation."""

    points: tuple[ReadPoint, ...]
    measurement_note: str

    @classmethod
    def from_json(cls, path: str | Path) -> "ContentionCurve":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        points = tuple(
            ReadPoint(
                payload_bytes=int(row["bytes"]),
                solo_ms=float(row["solo_ms"]),
                pair_ms=float(row["pair_ms"]),
            )
            for row in data["payload_curve"]
        )
        if len(points) < 2:
            raise ValueError("at least two paired-read measurements are required")
        if any(p.payload_bytes <= 0 or p.solo_ms <= 0 or p.pair_ms <= 0 for p in points):
            raise ValueError("contention measurements must be positive")
        if any(a.payload_bytes >= b.payload_bytes for a, b in zip(points, points[1:])):
            raise ValueError("contention points must be strictly sorted by payload")
        for row, point in zip(data["payload_curve"], points):
            stored_ratio = row.get("inflation")
            if stored_ratio is not None and not math.isclose(
                float(stored_ratio), point.inflation, rel_tol=0.015, abs_tol=0.015
            ):
                raise ValueError(
                    f"stored inflation for {point.payload_bytes} B does not match pair/solo times"
                )
        return cls(
            points=points,
            measurement_note=str(data.get("device_note", "")),
        )

    @property
    def min_payload_bytes(self) -> int:
        return self.points[0].payload_bytes

    @property
    def max_payload_bytes(self) -> int:
        return self.points[-1].payload_bytes

    def point_for(self, payload_bytes: float) -> PairTiming:
        """Return the expected completion time for two equal-size concurrent reads.

        * Within the measured range: log(payload)-log(time) interpolation.
        * Above the maximum: linear payload scaling using the final observed pair rate.
        * Below the minimum: no extrapolation; raise ``CalibrationRangeError``.

        The high-end rule is a transparent extrapolation, not a fitted physical law.
        """
        if not math.isfinite(payload_bytes) or payload_bytes <= 0:
            raise ValueError("payload_bytes must be a finite positive number")
        if payload_bytes < self.min_payload_bytes:
            raise CalibrationRangeError(
                f"{payload_bytes:.0f} B is below the {self.min_payload_bytes} B calibration minimum"
            )
        last = self.points[-1]
        if payload_bytes > self.max_payload_bytes:
            duration = last.pair_ms * payload_bytes / last.payload_bytes
            return PairTiming(duration, True, payload_bytes)
        if payload_bytes == self.max_payload_bytes:
            return PairTiming(last.pair_ms, False, payload_bytes)

        for left, right in zip(self.points, self.points[1:]):
            if left.payload_bytes <= payload_bytes <= right.payload_bytes:
                fraction = math.log(payload_bytes / left.payload_bytes) / math.log(
                    right.payload_bytes / left.payload_bytes
                )
                duration = math.exp(
                    math.log(left.pair_ms)
                    + fraction * math.log(right.pair_ms / left.pair_ms)
                )
                return PairTiming(duration, False, payload_bytes)
        raise RuntimeError("interpolation interval not found")


@dataclass(frozen=True)
class ReferenceCompute:
    """Scenario assumptions for a reference roofline, never live GPU measurements."""

    name: str
    hbm_gbps: float
    compute_tflops: float
    note: str = "assumed reference parameters"

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> "ReferenceCompute":
        return cls(
            name=name,
            hbm_gbps=float(data["hbm_gbps"]),
            compute_tflops=float(data["tflops"]),
            note=str(data.get("note", "assumed reference parameters")),
        )

    def __post_init__(self) -> None:
        if self.hbm_gbps <= 0 or self.compute_tflops <= 0:
            raise ValueError("reference HBM bandwidth and compute throughput must be positive")


@dataclass(frozen=True)
class Evaluation:
    batch: int
    drives: int
    payload_bytes_total: float
    payload_bytes_per_drive: float
    pair_completion_ms: float
    compute_window_ms: float
    admissible_under_reference: bool
    extrapolated_high: bool


class AdmissibilityPlanner:
    """Evaluate the sufficient paired-read hideability condition under assumptions."""

    def __init__(
        self,
        model: MoEModel,
        curve: ContentionCurve,
        compute: ReferenceCompute,
    ) -> None:
        self.model = model
        self.curve = curve
        self.compute = compute

    def compute_window_ms(self, batch: int) -> float:
        """Reference roofline time: max of HBM and arithmetic lower-bound terms."""
        if batch <= 0:
            raise ValueError("batch must be positive")
        hbm_ms = (
            self.model.streamed_weight_bytes(batch) / (self.compute.hbm_gbps * 1e9) * 1e3
        )
        arithmetic_ms = (
            2.0
            * self.model.active_params_per_token
            * batch
            / (self.compute.compute_tflops * 1e12)
            * 1e3
        )
        return max(hbm_ms, arithmetic_ms)

    def evaluate(self, batch: int, drives: int = 1) -> Evaluation:
        if batch <= 0 or drives <= 0:
            raise ValueError("batch and drives must be positive")
        total = self.model.payload_bytes(batch)
        per_drive = total / drives
        timing = self.curve.point_for(per_drive)
        compute_ms = self.compute_window_ms(batch)
        return Evaluation(
            batch=batch,
            drives=drives,
            payload_bytes_total=total,
            payload_bytes_per_drive=per_drive,
            pair_completion_ms=timing.completion_ms,
            compute_window_ms=compute_ms,
            admissible_under_reference=timing.completion_ms <= compute_ms,
            extrapolated_high=timing.extrapolated_high,
        )

    def theta_pair_at_batch1(self) -> dict[str, float | bool]:
        """B=1 bandwidth-only anchor; it is not a universal batch-shard law."""
        payload = self.model.payload_bytes(1)
        timing = self.curve.point_for(payload)
        beta_pair = payload / (timing.completion_ms / 1000.0) / 1e9
        theta = (
            payload
            * self.compute.compute_tflops
            * 1e12
            / (2.0 * self.model.active_params_per_token * beta_pair * 1e9)
        )
        return {
            "theta_pair_b1": theta,
            "pair_completion_b1_ms": timing.completion_ms,
            "group_window_equivalent_gbps_b1": beta_pair,
            "extrapolated_high": timing.extrapolated_high,
        }

    def _first_batch_in_calibration(self, drives: int, max_batch: int) -> int | None:
        """Find first B for which V(B)/drives reaches the measured lower bound."""
        max_payload = self.model.payload_bytes(max_batch) / drives
        if max_payload < self.curve.min_payload_bytes:
            return None
        lo, hi = 1, max_batch
        while lo < hi:
            mid = (lo + hi) // 2
            if self.model.payload_bytes(mid) / drives >= self.curve.min_payload_bytes:
                hi = mid
            else:
                lo = mid + 1
        return lo

    def minimum_batch_sufficient(
        self, drives: int, max_batch: int = 1_000_000
    ) -> dict[str, Any]:
        """Smallest calibrated batch passing the test, not an observed crossover."""
        if drives <= 0 or max_batch <= 0:
            raise ValueError("drives and max_batch must be positive")
        first_calibrated = self._first_batch_in_calibration(drives, max_batch)
        if first_calibrated is None:
            return {
                "batch": None,
                "status": "below_calibration_or_not_reached",
                "detail": "per-drive payload never reaches the calibrated minimum within max_batch",
            }

        def passes(batch: int) -> bool:
            return self.evaluate(batch, drives).admissible_under_reference

        if passes(first_calibrated):
            first = first_calibrated
        else:
            low = first_calibrated
            high = max(low + 1, 2 * low)
            while high <= max_batch and not passes(high):
                low, high = high, high * 2
            if high > max_batch:
                high = max_batch
                if high <= low or not passes(high):
                    return {"batch": None, "status": "not_found_within_search_limit"}
            while low + 1 < high:
                mid = (low + high) // 2
                if passes(mid):
                    high = mid
                else:
                    low = mid
            first = high

        result = self.evaluate(first, drives)
        return {
            "batch": first,
            "status": "upper_extrapolated" if result.extrapolated_high else "interpolated",
            "pair_completion_ms": result.pair_completion_ms,
            "compute_window_ms": result.compute_window_ms,
            "payload_bytes_per_drive": result.payload_bytes_per_drive,
        }

    def minimum_drives_sufficient(
        self, batch: int, max_drives: int = 100_000
    ) -> dict[str, Any]:
        """Find first passing drive count while its per-drive request remains calibrated."""
        if batch <= 0 or max_drives <= 0:
            raise ValueError("batch and max_drives must be positive")
        total = self.model.payload_bytes(batch)
        for drives in range(1, max_drives + 1):
            per_drive = total / drives
            if per_drive < self.curve.min_payload_bytes:
                return {
                    "drives": None,
                    "status": "below_calibration",
                    "detail": "passing would require unmeasured sub-256-KiB per-drive requests",
                }
            result = self.evaluate(batch, drives)
            if result.admissible_under_reference:
                return {
                    "drives": drives,
                    "status": "upper_extrapolated" if result.extrapolated_high else "interpolated",
                }
        return {"drives": None, "status": "search_limit"}

    def summarize(self, max_batch: int = 1_000_000) -> dict[str, Any]:
        theta = self.theta_pair_at_batch1()
        b1 = self.evaluate(1, 1)
        return {
            "model": self.model.name,
            "compute_profile": self.compute.name,
            "theta_pair_b1": theta["theta_pair_b1"],
            "theta_pair_b1_extrapolated_high": theta["extrapolated_high"],
            "pair_completion_b1_ms": theta["pair_completion_b1_ms"],
            "group_window_equivalent_gbps_b1": theta["group_window_equivalent_gbps_b1"],
            "compute_window_b1_ms": b1.compute_window_ms,
            "sufficient_batch_s1": self.minimum_batch_sufficient(1, max_batch),
            "sufficient_batch_s16": self.minimum_batch_sufficient(16, max_batch),
            "sufficient_drives_b1": self.minimum_drives_sufficient(1),
            "assumptions": [
                "independent uniform top-k routing across tokens",
                "no experts resident in RAM/VRAM; each distinct expert is read from SSD",
                "two equal-sized concurrent reads provide a symmetric group-makespan proxy, not a mixed-size demand/prefetch model",
                "S identical independent drives split the payload evenly",
                "compute/HBM roofline parameters are assumed reference inputs, not measurements",
                "the test is a sufficient reference-model condition, not an observed system crossover",
            ],
        }
