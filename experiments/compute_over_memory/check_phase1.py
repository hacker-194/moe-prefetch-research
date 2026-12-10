#!/usr/bin/env python3
"""Gate 1 check: the Phase 1 data must be internally consistent and physically plausible.

Fails loudly if a run is missing roles, has timestamps out of order, has unaligned
I/O, or if the measured demand tail does not inflate under in-flight prefetch.
This is the single runnable check for the Phase 1 harness.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PH1 = ROOT / "results" / "compute_over_memory" / "phase1"

fails: list[str] = []
checks = 0


def check(cond: bool, msg: str) -> None:
    global checks
    checks += 1
    if not cond:
        fails.append(msg)
        print(f"[FAIL] {msg}")
    else:
        print(f"[PASS] {msg}")


def main() -> int:
    runs = sorted(glob.glob(str(PH1 / "run_*.json")))
    check(bool(runs), "phase 1 run JSON exists")
    if not runs:
        return 1
    run = json.loads(Path(runs[-1]).read_text())
    recs = run["validity_checks"]

    check(recs["total_requests"] >= 5000, f"enough request records ({recs['total_requests']})")
    check(recs["request_roles_present"] == ["demand", "prefetch"], "both demand and prefetch roles recorded")
    check(recs["all_requests_have_three_timestamps"], "every request has submit/submit-done/complete timestamps")
    check(recs["all_sizes_4kib_aligned"] and recs["all_offsets_4kib_aligned"], "all I/O 4 KiB aligned")
    check(recs["scratch_contains_written_blocks"], "scratch contains written extents (no unwritten-extent reads)")

    # solo: larger payload must take longer
    solo = run["solo"]
    order = sorted(solo.values(), key=lambda v: v["demand_bytes"])
    check(all(a["demand"]["p50_ms"] < b["demand"]["p50_ms"] for a, b in zip(order, order[1:])),
          "solo p50 increases with payload size")
    check(all(0.2 <= v["gb_per_s_p50"] <= 8.0 for v in solo.values()),
          "solo throughput within physical band (0.2-8 GB/s)")

    # mixed: prefetches genuinely in flight and demand inflated
    qd = run["qd_sweep"]
    check(all(v["prefetch_inflight_fraction"] >= 0.8 for v in qd.values()),
          ">=80% of prefetches still in flight when demand is submitted")
    base = solo["d4194304"]["demand"]["p50_ms"] if "d4194304" in solo else None
    if base:
        top = max(qd.values(), key=lambda v: v["qd"])
        check(top["demand"]["p50_ms"] > 2 * base,
              f"demand p50 at QD={top['qd']} ({top['demand']['p50_ms']:.2f} ms) > 2x solo ({base:.2f} ms)")

    # timestamps must never go backwards
    bad_ts = 0
    import csv
    with open(run["requests_csv"]) as f:
        next(f)  # header row written by run_phase1.py
        for row in csv.DictReader(f, fieldnames=["tag", "label", "req_id", "rep", "role", "qd",
                                                 "bytes", "offset", "t_submit_ns",
                                                 "t_submit_done_ns", "t_complete_ns", "latency_ns"]):
            a, b, c = int(row["t_submit_ns"]), int(row["t_submit_done_ns"]), int(row["t_complete_ns"])
            if not (a <= b <= c):
                bad_ts += 1
    check(bad_ts == 0, f"no timestamp inversions in per-request CSV (bad={bad_ts})")

    print(f"\n{checks - len(fails)}/{checks} checks passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
