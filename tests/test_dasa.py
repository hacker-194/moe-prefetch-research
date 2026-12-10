import json
import tempfile
import unittest
from pathlib import Path
from moe_offload.dasa import (
    DasaController, DemandForecast, EmpiricalInterferenceModel, PrefetchCandidate,
)

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "results/experiment3/raw/arrival_interference_dec10_30.json"


class DasaModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = EmpiricalInterferenceModel.from_experiment3_json(PROFILE)

    def test_builds_twelve_exact_calibration_cells(self):
        self.assertEqual(len(self.model.cells), 12)

    def test_known_exact_cell(self):
        cell = self.model.lookup(134217728, -5.0)
        self.assertIsNotNone(cell)
        self.assertEqual(cell.n, 30)
        self.assertGreater(cell.median_ratio, 5.0)

    def test_unknown_size_fails_closed(self):
        self.assertIsNone(self.model.lookup(32 * (1 << 20), -5.0))

    def test_unknown_offset_fails_closed(self):
        self.assertIsNone(self.model.lookup(64 * (1 << 20), -2.0))

    def test_model_labels_p95_as_empirical_not_guarantee(self):
        self.assertIn("not a predictive guarantee", self.model.to_dict()["warning"])


class DasaPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = EmpiricalInterferenceModel.from_experiment3_json(PROFILE)
        cls.controller = DasaController(cls.model, max_demand_slowdown=1.25)
        cls.demand = DemandForecast("D", 10.0, 14.2, 7.1)

    def candidate(self, **kw):
        values = dict(candidate_id="P", size_bytes=128 * (1 << 20), submit_ms=5.0,
                      predicted_transfer_ms=45.0, expected_stall_avoided_ms=120.0,
                      latest_useful_ms=90.0, cache_eviction_cost_ms=5.0)
        values.update(kw)
        return PrefetchCandidate(**values)

    def test_early_large_candidate_is_deferred_if_plus_five_is_safe(self):
        d = self.controller.decide(self.demand, self.candidate())
        self.assertIn(d.action, {"DEFER", "REJECT"})
        if d.action == "DEFER":
            self.assertEqual(d.submit_at_ms, 15.0)

    def test_unknown_profile_rejects(self):
        d = self.controller.decide(self.demand, self.candidate(size_bytes=32 * (1 << 20)))
        self.assertEqual(d.action, "REJECT")

    def test_after_demand_candidate_uses_positive_offset_cell(self):
        d = self.controller.decide(self.demand, self.candidate(submit_ms=15.0, latest_useful_ms=90.0))
        self.assertIn(d.action, {"ADMIT", "DEFER", "REJECT"})
        self.assertIsNotNone(d.calibration_cell)
        self.assertEqual(d.calibration_cell["arrival_offset_ms"], 5.0)

    def test_negative_budget_factor_rejected(self):
        with self.assertRaises(ValueError):
            DasaController(self.model, max_demand_slowdown=0.9)


if __name__ == "__main__":
    unittest.main()
