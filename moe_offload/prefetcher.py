"""Analytical lookahead estimation; deliberately does not execute asynchronous I/O."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .criterion import AdmissibilityPlanner


@dataclass(frozen=True)
class LookaheadEstimate:
    required_layers: int
    available_layers: int
    within_budget: bool
    pair_completion_ms: float
    one_layer_compute_window_ms: float
    safety_margin: float


def estimate_lookahead(
    planner: AdmissibilityPlanner,
    batch: int,
    drives: int = 1,
    safety_margin: float = 1.2,
    configured_max: int | None = None,
) -> LookaheadEstimate:
    """Estimate layer windows needed to cover a paired read under the reference model."""
    if not math.isfinite(safety_margin) or safety_margin < 1.0:
        raise ValueError("safety_margin must be finite and >= 1")
    evaluation = planner.evaluate(batch, drives)
    one_layer_window = planner.compute_window_ms(batch) / planner.model.layers
    required = max(1, math.ceil(evaluation.pair_completion_ms / one_layer_window * safety_margin))
    available = planner.model.layers if configured_max is None else min(
        configured_max, planner.model.layers
    )
    if available <= 0:
        raise ValueError("configured_max must be positive")
    return LookaheadEstimate(
        required_layers=required,
        available_layers=available,
        within_budget=required <= available,
        pair_completion_ms=evaluation.pair_completion_ms,
        one_layer_compute_window_ms=one_layer_window,
        safety_margin=safety_margin,
    )
