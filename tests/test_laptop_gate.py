import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_laptop_gate",
    ROOT / "experiments" / "compute_over_memory" / "run_laptop_gate.py",
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class LaptopGateTests(unittest.TestCase):
    def test_percentile_interpolates(self):
        self.assertEqual(module.percentile([1.0, 2.0, 3.0, 4.0], 0.5), 2.5)

    def test_summary_rejects_empty_data(self):
        with self.assertRaises(ValueError):
            module.summary([])


if __name__ == "__main__":
    unittest.main()
