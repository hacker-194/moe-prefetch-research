import importlib.util
import json
import random
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "experiments/diagnostic_validation/measure_experiment4.py"
if not MODULE_PATH.is_file():
    # The E4 harness is not part of this artifact (see results/INVALIDATED.md).
    # Skipping is explicit: these tests are unrun, not passing.
    raise unittest.SkipTest("Experiment 4 harness not bundled in this artifact")
SPEC = importlib.util.spec_from_file_location("measure_experiment4", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class Experiment4WorkloadTests(unittest.TestCase):
    def setUp(self):
        self.workload = MODULE.load_workload(ROOT / "experiments/diagnostic_validation/workload.json")

    def test_eight_banks_form_four_gib_working_set(self):
        self.assertEqual(self.workload["bank_count"], 8)
        self.assertEqual(self.workload["bank_count"] * self.workload["bank_size_bytes"], 4 * (1 << 30))

    def test_all_bank_extents_are_aligned_nonoverlapping_and_in_bounds(self):
        w = self.workload
        for bank in range(w["bank_count"]):
            d0 = w["demand"]["base_offset_within_bank_bytes"] + bank * w["demand"]["bank_offset_stride_bytes"]
            p0 = w["prefetch_base_offset_within_bank_bytes"] + bank * w["prefetch_bank_offset_stride_bytes"]
            d1 = d0 + w["demand"]["size_bytes"]
            p1 = p0 + max(w["prefetch_sizes_bytes"])
            self.assertEqual(d0 % 4096, 0)
            self.assertEqual(p0 % 4096, 0)
            self.assertLessEqual(d1 + w["guard_gap_bytes"], p0)
            self.assertLessEqual(p1, w["bank_size_bytes"])

    def test_order_balance_per_configuration(self):
        cfgs = MODULE.configurations(self.workload)
        orders = MODULE.balanced_orders(30, cfgs, random.Random(123))
        for cfg in cfgs:
            count = sum(x[0] == "demand_only" for x in orders[cfg["config_id"]])
            self.assertEqual(count, 15)

    def test_fixed_extent_mode_reuses_one_bank(self):
        for seed in range(10):
            banks = MODULE.balanced_banks(30, 8, random.Random(seed), "fixed")
            self.assertEqual(len(set(banks)), 1)

    def test_unknown_extent_mode_rejected(self):
        with self.assertRaises(ValueError):
            MODULE.balanced_banks(5, 8, random.Random(3), "randomish")

    def test_bank_assignments_balanced_per_configuration(self):
        for seed in range(10):
            banks = MODULE.balanced_banks(30, 8, random.Random(seed))
            counts = list(__import__("collections").Counter(banks).values())
            self.assertLessEqual(max(counts) - min(counts), 1)


if __name__ == "__main__":
    unittest.main()
