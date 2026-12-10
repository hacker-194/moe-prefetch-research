"""Unit tests for the contention-aware analytical model."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

from moe_offload.criterion import (
    AdmissibilityPlanner,
    CalibrationRangeError,
    ContentionCurve,
    MoEModel,
    ReadPoint,
    ReferenceCompute,
)
from moe_offload.prefetcher import estimate_lookahead

ROOT = Path(__file__).resolve().parents[1]


class MoEModelTests(unittest.TestCase):
    def test_batch_one_unique_experts_equals_top_k(self) -> None:
        model = MoEModel.from_json(ROOT / "configs" / "mixtral-8x7b.json")
        self.assertAlmostEqual(model.unique_experts(1), model.top_k)

    def test_unique_experts_increases_and_saturates(self) -> None:
        model = MoEModel.from_json(ROOT / "configs" / "deepseek-moe-16b.json")
        self.assertLess(model.unique_experts(1), model.unique_experts(8))
        self.assertLessEqual(model.unique_experts(1_000_000), model.experts_per_layer)
        self.assertAlmostEqual(model.unique_experts(1_000_000), model.experts_per_layer, places=7)

    def test_invalid_batch_rejected(self) -> None:
        model = MoEModel.from_json(ROOT / "configs" / "mixtral-8x7b.json")
        with self.assertRaises(ValueError):
            model.payload_bytes(0)


class ContentionCurveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.curve = ContentionCurve.from_json(ROOT / "results" / "contention_measured.json")

    def test_anchor_group_window_equivalent_and_aggregate_rates_differ_by_two(self) -> None:
        point = self.curve.points[-1]
        self.assertAlmostEqual(point.group_window_equivalent_gbps, 1.7213353, places=5)
        self.assertAlmostEqual(point.aggregate_pair_gbps, 3.4426706, places=5)
        self.assertAlmostEqual(point.aggregate_pair_gbps, 2 * point.group_window_equivalent_gbps)

    def test_anchor_pair_group_completion_time_is_directly_measured(self) -> None:
        timing = self.curve.point_for(198_180_864)
        self.assertAlmostEqual(timing.completion_ms, 115.132, places=3)
        self.assertFalse(timing.extrapolated_high)

    def test_log_log_interpolation(self) -> None:
        left, right = self.curve.points[0], self.curve.points[1]
        payload = math.sqrt(left.payload_bytes * right.payload_bytes)
        result = self.curve.point_for(payload)
        expected = math.sqrt(left.pair_ms * right.pair_ms)
        self.assertAlmostEqual(result.completion_ms, expected, places=8)
        self.assertFalse(result.extrapolated_high)

    def test_high_extrapolation_uses_final_measured_pair_rate(self) -> None:
        last = self.curve.points[-1]
        result = self.curve.point_for(2 * last.payload_bytes)
        self.assertAlmostEqual(result.completion_ms, 2 * last.pair_ms, places=8)
        self.assertTrue(result.extrapolated_high)

    def test_low_extrapolation_is_refused(self) -> None:
        with self.assertRaises(CalibrationRangeError):
            self.curve.point_for(self.curve.min_payload_bytes - 1)

    def test_mismatched_inflation_metadata_rejected(self) -> None:
        source = json.loads((ROOT / "results" / "contention_measured.json").read_text())
        source["payload_curve"][0]["inflation"] = 9.0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps(source))
            with self.assertRaises(ValueError):
                ContentionCurve.from_json(path)


class PlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        model = MoEModel.from_json(ROOT / "configs" / "mixtral-8x7b.json")
        curve = ContentionCurve.from_json(ROOT / "results" / "contention_measured.json")
        cls.compute = ReferenceCompute("test", hbm_gbps=128, compute_tflops=6)
        cls.planner = AdmissibilityPlanner(model, curve, cls.compute)

    def test_compute_window_is_positive(self) -> None:
        self.assertGreater(self.planner.compute_window_ms(1), 0)

    def test_mixtral_batch_one_pair_time_is_anchor(self) -> None:
        result = self.planner.evaluate(1, 1)
        self.assertAlmostEqual(result.pair_completion_ms, 115.132, places=3)
        self.assertFalse(result.admissible_under_reference)

    def test_summary_records_extrapolation_and_calibration_status(self) -> None:
        summary = self.planner.summarize()
        self.assertTrue(summary["sufficient_batch_s1"]["status"] == "upper_extrapolated")
        self.assertEqual(summary["sufficient_batch_s1"]["batch"], 3284)
        self.assertEqual(summary["sufficient_batch_s16"]["batch"], 214)

    def test_lookahead_is_only_an_estimate(self) -> None:
        result = estimate_lookahead(self.planner, batch=1, drives=1, configured_max=2)
        self.assertGreater(result.required_layers, 0)
        self.assertEqual(result.available_layers, 2)
        self.assertFalse(result.within_budget)

    def test_invalid_drive_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.planner.evaluate(1, 0)


if __name__ == "__main__":
    unittest.main()
