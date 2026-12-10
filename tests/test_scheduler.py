"""Tests for the DASA async scheduler."""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from moe_offload.dasa import EmpiricalInterferenceModel
from moe_offload.scheduler import (
    DemandPriorityScheduler,
    AdaptiveThresholdController,
    BoundedOutstandingTracker,
    RequestContext,
    RequestPriority,
    RequestState,
)


class TestAdaptiveThresholdController(unittest.TestCase):
    """Test the adaptive threshold controller."""

    def test_initial_threshold(self):
        controller = AdaptiveThresholdController()
        self.assertEqual(controller.get_threshold(), 1.25)

    def test_observe_latency(self):
        controller = AdaptiveThresholdController(baseline_demand_p95_ms=10.0)
        # Need at least 5 observations for percentile computation
        for _ in range(5):
            controller.observe_demand_latency(12.0)  # 1.2x baseline
        self.assertAlmostEqual(controller.get_current_p95_ratio(), 1.2, places=1)

    def test_threshold_tightens_under_pressure(self):
        controller = AdaptiveThresholdController(
            max_demand_slowdown=1.5,
            baseline_demand_p95_ms=10.0,
            target_p95_ratio=1.25,
        )
        # Observe latencies that exceed target (1.25 * 10 = 12.5ms)
        for _ in range(10):
            controller.observe_demand_latency(15.0)  # 1.5x baseline = 1.5 ratio > 1.25 target
        controller.update_threshold()
        # Threshold should decrease
        self.assertLess(controller.get_threshold(), 1.5)

    def test_threshold_relaxes_with_headroom(self):
        controller = AdaptiveThresholdController(
            max_demand_slowdown=1.15,
            baseline_demand_p95_ms=10.0,
            target_p95_ratio=1.25,
        )
        # Observe latencies well within target
        for _ in range(10):
            controller.observe_demand_latency(9.0)  # 0.9x baseline
        controller.update_threshold()
        # Threshold should increase (but not beyond max)
        self.assertGreaterEqual(controller.get_threshold(), 1.15)

    def test_min_max_bounds(self):
        controller = AdaptiveThresholdController(
            max_demand_slowdown=1.5,
            min_slowdown=1.10,
            max_slowdown=2.0,
            baseline_demand_p95_ms=10.0,
        )
        # Extreme pressure
        for _ in range(20):
            controller.observe_demand_latency(50.0)
        controller.update_threshold()
        self.assertGreaterEqual(controller.get_threshold(), 1.10)

        # Reset and test max
        controller = AdaptiveThresholdController(
            max_demand_slowdown=1.9,
            min_slowdown=1.10,
            max_slowdown=2.0,
            baseline_demand_p95_ms=10.0,
        )
        for _ in range(20):
            controller.observe_demand_latency(5.0)
        controller.update_threshold()
        self.assertLessEqual(controller.get_threshold(), 2.0)


class TestBoundedOutstandingTracker(unittest.TestCase):
    """Test the bounded outstanding request tracker."""

    def test_demand_acquire_release(self):
        tracker = BoundedOutstandingTracker(max_outstanding=4, max_prefetch_outstanding=2)
        self.assertTrue(tracker.acquire_demand())
        self.assertTrue(tracker.acquire_demand())
        self.assertTrue(tracker.acquire_demand())
        self.assertTrue(tracker.acquire_demand())
        self.assertFalse(tracker.acquire_demand())  # At limit
        tracker.release_demand()
        self.assertTrue(tracker.acquire_demand())  # Slot freed

    def test_prefetch_acquire_release(self):
        tracker = BoundedOutstandingTracker(max_outstanding=4, max_prefetch_outstanding=2)
        self.assertTrue(tracker.acquire_prefetch())
        self.assertTrue(tracker.acquire_prefetch())
        self.assertFalse(tracker.acquire_prefetch())  # Prefetch limit reached

    def test_total_limit_enforced(self):
        tracker = BoundedOutstandingTracker(max_outstanding=3, max_prefetch_outstanding=3)
        tracker.acquire_demand()
        tracker.acquire_demand()
        self.assertTrue(tracker.acquire_prefetch())  # 3rd slot
        self.assertFalse(tracker.acquire_prefetch())  # Total limit reached

    def test_stats(self):
        tracker = BoundedOutstandingTracker(max_outstanding=8, max_prefetch_outstanding=4)
        tracker.acquire_demand()
        tracker.acquire_demand()
        tracker.acquire_prefetch()
        stats = tracker.get_stats()
        self.assertEqual(stats["demand_outstanding"], 2)
        self.assertEqual(stats["prefetch_outstanding"], 1)
        self.assertEqual(stats["total_outstanding"], 3)
        self.assertEqual(stats["max_outstanding"], 8)


class TestSchedulerIntegration(unittest.TestCase):
    """Integration tests for the scheduler (requires temp file)."""

    def setUp(self):
        # Create a temp file with some data
        self.temp_file = tempfile.NamedTemporaryFile(delete=False)
        self.temp_file.write(os.urandom(1024 * 1024))  # 1MB
        self.temp_file.close()

        # Create a minimal calibration model for testing
        self.calib_path = Path(tempfile.mkdtemp()) / "test_calib.json"
        calib_data = {
            "complete": True,
            "pairs": [
                {
                    "config": {
                        "prefetch_size_bytes": 134217728,  # 128MB
                        "prefetch_arrival_offset_ms": 5.0,
                    },
                    "conditions": {
                        "demand_only": {"requests": [{"service_time_ms": 7.0, "request_type": "demand"}]},
                        "mixed": {
                            "requests": [
                                {"service_time_ms": 7.0, "request_type": "demand"},
                                {"service_time_ms": 45.0, "request_type": "prefetch"},
                            ]
                        },
                    },
                },
                {
                    "config": {
                        "prefetch_size_bytes": 134217728,
                        "prefetch_arrival_offset_ms": 10.0,
                    },
                    "conditions": {
                        "demand_only": {"requests": [{"service_time_ms": 7.0, "request_type": "demand"}]},
                        "mixed": {
                            "requests": [
                                {"service_time_ms": 7.5, "request_type": "demand"},
                                {"service_time_ms": 40.0, "request_type": "prefetch"},
                            ]
                        },
                    },
                },
            ],
        }
        self.calib_path.write_text(json.dumps(calib_data))

    def tearDown(self):
        os.unlink(self.temp_file.name)
        if self.calib_path.exists():
            self.calib_path.unlink()
        # Clean up temp dir
        import shutil
        shutil.rmtree(self.calib_path.parent, ignore_errors=True)

    def test_scheduler_start_stop(self):
        """Test scheduler lifecycle."""
        async def run_test():
            model = EmpiricalInterferenceModel.from_experiment3_json(self.calib_path)
            scheduler = DemandPriorityScheduler(
                model=model,
                file_path=self.temp_file.name,
                max_outstanding=4,
                max_prefetch_outstanding=2,
            )
            await scheduler.start()
            self.assertTrue(scheduler._running)
            self.assertIsNotNone(scheduler._fd)
            await scheduler.stop()
            self.assertFalse(scheduler._running)
            self.assertIsNone(scheduler._fd)

        asyncio.run(run_test())

    def test_submit_demand(self):
        """Test submitting a demand request."""
        async def run_test():
            model = EmpiricalInterferenceModel.from_experiment3_json(self.calib_path)
            scheduler = DemandPriorityScheduler(
                model=model,
                file_path=self.temp_file.name,
            )
            await scheduler.start()

            ctx = await scheduler.submit_demand(
                offset_bytes=0,
                size_bytes=4096,
                service_budget_ms=10.0,
            )
            self.assertEqual(ctx.priority, RequestPriority.DEMAND)
            self.assertEqual(ctx.state, RequestState.PENDING)

            await scheduler.stop()

        asyncio.run(run_test())

    def test_submit_prefetch_admit(self):
        """Test prefetch admission decision."""
        async def run_test():
            model = EmpiricalInterferenceModel.from_experiment3_json(self.calib_path)
            scheduler = DemandPriorityScheduler(
                model=model,
                file_path=self.temp_file.name,
                max_demand_slowdown=2.0,  # Lenient for test
            )
            await scheduler.start()

            demand = type('DemandForecast', (), {
                'demand_id': 'D1',
                'arrival_ms': 0.0,
                'service_budget_ms': 14.2,
                'baseline_service_p95_ms': 7.1,
            })()

            ctx = await scheduler.submit_prefetch(
                offset_bytes=4096,
                size_bytes=134217728,
                demand_forecast=demand,
                predicted_transfer_ms=45.0,
                expected_stall_avoided_ms=120.0,
                latest_useful_ms=90.0,
            )
            self.assertEqual(ctx.priority, RequestPriority.PREFETCH)
            self.assertIn(ctx.admission_action, ["ADMIT", "DEFER", "REJECT"])

            await scheduler.stop()

        asyncio.run(run_test())

    def test_priority_queue_ordering(self):
        """Test that demand requests are prioritized over prefetch in the queue."""
        async def run_test():
            model = EmpiricalInterferenceModel.from_experiment3_json(self.calib_path)
            scheduler = DemandPriorityScheduler(
                model=model,
                file_path=self.temp_file.name,
            )
            await scheduler.start()

            # Manually add items to queue to test priority ordering
            from moe_offload.scheduler import RequestContext, RequestPriority, RequestState
            import time

            # Add prefetch first (priority 1)
            prefetch_ctx = RequestContext(
                request_id="prefetch_1",
                priority=RequestPriority.PREFETCH,
                size_bytes=4096,
                offset_bytes=0,
                file_path=self.temp_file.name,
                submit_time_ns=time.time_ns(),
            )
            async with scheduler._queue_lock:
                heapq.heappush(scheduler._queue, (prefetch_ctx.priority.value, scheduler._sequence, prefetch_ctx))
                scheduler._sequence += 1

            # Add demand second (priority 0 - higher)
            demand_ctx = RequestContext(
                request_id="demand_1",
                priority=RequestPriority.DEMAND,
                size_bytes=4096,
                offset_bytes=4096,
                file_path=self.temp_file.name,
                submit_time_ns=time.time_ns(),
            )
            async with scheduler._queue_lock:
                heapq.heappush(scheduler._queue, (demand_ctx.priority.value, scheduler._sequence, demand_ctx))
                scheduler._sequence += 1

            # Check queue ordering (demand should be first despite being added second)
            async with scheduler._queue_lock:
                self.assertEqual(len(scheduler._queue), 2)
                # First item should be demand (priority 0)
                self.assertEqual(scheduler._queue[0][0], RequestPriority.DEMAND.value)
                self.assertEqual(scheduler._queue[1][0], RequestPriority.PREFETCH.value)

            await scheduler.stop()

        import heapq
        import time
        asyncio.run(run_test())

    def test_metrics_collection(self):
        """Test metrics are collected correctly."""
        async def run_test():
            model = EmpiricalInterferenceModel.from_experiment3_json(self.calib_path)
            scheduler = DemandPriorityScheduler(
                model=model,
                file_path=self.temp_file.name,
            )
            await scheduler.start()

            demand = type('DemandForecast', (), {
                'demand_id': 'D1',
                'arrival_ms': 0.0,
                'service_budget_ms': 14.2,
                'baseline_service_p95_ms': 7.1,
            })()

            await scheduler.submit_demand(0, 4096, 10.0)
            await scheduler.submit_prefetch(4096, 4096, demand, 1.0, 10.0, 20.0)

            # Wait for completion
            await asyncio.sleep(0.5)

            metrics = scheduler.get_metrics()
            self.assertIn("demand", metrics)
            self.assertIn("prefetch", metrics)
            self.assertIn("threshold_controller", metrics)
            self.assertIn("outstanding", metrics)

            await scheduler.stop()

        asyncio.run(run_test())


if __name__ == "__main__":
    unittest.main()