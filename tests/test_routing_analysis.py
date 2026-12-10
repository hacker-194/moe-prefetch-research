"""The routing validator must reject a uniform histogram and accept skew."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from experiments.compute_over_memory.analyze_routing import analyze


def write_trace(path: Path, pick) -> None:
    """One layer, 48 tokens, 8 experts; `pick(token)` returns the top-8 ids."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        for token in range(48):
            chosen = set(pick(token))
            probs = {e: 0.001 for e in range(64)}
            for e in chosen:
                probs[e] = 0.12
            total = sum(probs.values())
            for expert, prob in probs.items():
                writer.writerow([0, 0, token, expert, f"{prob / total:.9g}"])


class RoutingValidationTest(unittest.TestCase):
    def test_uniform_assignment_is_rejected(self) -> None:
        # Round-robin: every expert is picked exactly six times, which is what a
        # reordered buffer looks like, not a learned router.
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.csv"
            write_trace(raw, lambda t: [(t * 8 + i) % 64 for i in range(8)])
            stats = analyze(raw, Path(tmp) / "out")
            self.assertFalse(stats["validated_non_uniform"])

    def test_skewed_assignment_is_accepted(self) -> None:
        # A few experts dominate and the rest appear rarely.
        popular = [0, 1, 2, 3]
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.csv"
            write_trace(raw, lambda t: popular + [4 + ((t * 3 + i) % 60) for i in range(4)])
            stats = analyze(raw, Path(tmp) / "out")
            self.assertTrue(stats["validated_non_uniform"])
            self.assertEqual(stats["n_layers"], 1)
            self.assertEqual(stats["n_tokens"], 48)


if __name__ == "__main__":
    unittest.main()
