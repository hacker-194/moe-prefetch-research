#!/usr/bin/env python3
"""Gate 3 check: the low-rank-delta claim must follow from the saved SVD rows.

Fails if the analysis JSON is missing, if fewer than the declared samples were
measured, or if the recorded error is misreported relative to the CSV.
"""
from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P3 = ROOT / "results" / "compute_over_memory" / "phase3"


def main() -> int:
    runs = sorted(glob.glob(str(P3 / "analysis_*.json")))
    if not runs:
        print("[FAIL] phase 3 analysis JSON missing")
        return 1
    data = json.loads(Path(runs[-1]).read_text())
    rows = list(csv.DictReader(open(data["csv"])))
    fails = 0

    expected = 16 * len(data["sampled_experts"]) * 3 * 4
    if len(rows) != expected:
        print(f"[FAIL] expected {expected} SVD rows, found {len(rows)}")
        fails += 1
    else:
        print(f"[PASS] {len(rows)} SVD rows = 16 layers x {len(data['sampled_experts'])} experts x 3 matrices x 4 ranks")

    for rank, rec in data["rank_error"].items():
        vals = [float(r["rel_fro_err"]) for r in rows if r["rank"] == rank]
        if not vals or abs(sum(vals) / len(vals) - rec["mean_rel_fro_err"]) > 1e-9:
            print(f"[FAIL] rank {rank} mean does not match CSV")
            fails += 1
        if rec["n"] != len(vals):
            print(f"[FAIL] rank {rank} n mismatch")
            fails += 1
    if not fails:
        print("[PASS] every reported per-rank mean matches the CSV rows")

    r128 = data["rank_error"]["128"]
    if r128["mean_rel_fro_err"] <= 0.5:
        print(f"[FAIL] rank-128 error {r128['mean_rel_fro_err']:.3f} would contradict the falsification claim")
        fails += 1
    else:
        print(f"[PASS] rank-128 mean rel. error {r128['mean_rel_fro_err']:.3f} > 0.5 (low-rank claim falsified)")

    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
