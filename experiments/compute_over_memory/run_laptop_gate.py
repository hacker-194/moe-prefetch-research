#!/usr/bin/env python3
"""Run a small, reproducible laptop gate experiment against the local SSD."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BENCH = HERE / "uring_bench"
DEFAULT_SCRATCH = ROOT / "results" / "laptop_gate" / "scratch.bin"
DEFAULT_OUT = ROOT / "results" / "laptop_gate" / "run.json"
MIB = 1024 * 1024


def percentile(values: list[float], p: float) -> float:
    if not values:
        raise ValueError("cannot compute percentile of empty data")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * p
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def ensure_scratch(path: Path, size_bytes: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    marker = path.with_suffix(".written")
    if path.exists() and path.stat().st_size == size_bytes and marker.exists():
        return
    if path.exists():
        path.unlink()
    subprocess.run(["fallocate", "-l", str(size_bytes), str(path)], check=True)
    subprocess.run(
        ["dd", "if=/dev/zero", f"of={path}", "bs=1M", "count=" + str(size_bytes // MIB),
         "oflag=direct", "conv=notrunc"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(["sync"], check=True)
    marker.write_text(str(size_bytes) + "\n", encoding="utf-8")


def run_config(
    scratch: Path,
    output_dir: Path,
    mode: str,
    demand_bytes: int,
    prefetch_bytes: int,
    qd: int,
    delay_us: int,
    reps: int,
) -> tuple[list[float], list[float]]:
    tag = f"{mode}_d{demand_bytes}_p{prefetch_bytes}_q{qd}_u{delay_us}"
    output = output_dir / f"{tag}.csv"
    command = [
        str(BENCH),
        "--file", str(scratch),
        "--mode", mode,
        "--solo-bytes", str(demand_bytes),
        "--reps", str(reps),
        "--warmup", "3",
        "--out", str(output),
        "--seed", "20261211",
    ]
    if mode == "mixed":
        command += ["--prefetch-bytes", str(prefetch_bytes), "--qd", str(qd), "--delay-us", str(delay_us)]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or f"benchmark failed with exit code {completed.returncode}")

    demand_ms: list[float] = []
    prefetch_ms: list[float] = []
    with output.open(encoding="utf-8") as handle:
        body = [line for line in handle if not line.startswith("#")]
    reader = csv.DictReader(
        body,
        fieldnames=["req_id", "rep", "role", "qd", "bytes", "offset",
                    "t_submit_ns", "t_submit_done_ns", "t_complete_ns", "latency_ns"],
    )
    for row in reader:
        latency_ms = int(row["latency_ns"]) / 1e6
        if row["role"] == "demand":
            demand_ms.append(latency_ms)
        else:
            prefetch_ms.append(latency_ms)
    return demand_ms, prefetch_ms


def summary(values: list[float]) -> dict[str, float | int]:
    return {
        "n": len(values),
        "p50_ms": percentile(values, 0.50),
        "p95_ms": percentile(values, 0.95),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demand-mib", type=int, default=4)
    parser.add_argument("--prefetch-mib", type=int, default=16)
    parser.add_argument("--delay-us", type=int, default=200)
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--budget-p95", type=float, default=1.25)
    parser.add_argument("--scratch", type=Path, default=DEFAULT_SCRATCH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if args.demand_mib <= 0 or args.prefetch_mib <= 0 or args.reps <= 0:
        raise ValueError("sizes and repeats must be positive")
    if args.delay_us < 0:
        raise ValueError("delay-us must be >= 0")
    if args.budget_p95 < 1:
        raise ValueError("budget-p95 must be >= 1")
    if not BENCH.exists():
        raise RuntimeError(f"missing benchmark binary: {BENCH}; build experiments/compute_over_memory/uring_bench.c")

    demand_bytes = args.demand_mib * MIB
    prefetch_bytes = args.prefetch_mib * MIB
    scratch_bytes = 2 * 1024 * MIB
    ensure_scratch(args.scratch, scratch_bytes)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    solo, _ = run_config(
        args.scratch, args.out.parent, "solo", demand_bytes, prefetch_bytes, 0, 0, args.reps
    )
    solo_stats = summary(solo)
    configs = []
    allowed_qd = 0

    for qd in (1, 4, 8):
        demand, prefetch = run_config(
            args.scratch, args.out.parent, "mixed", demand_bytes,
            prefetch_bytes, qd, args.delay_us, args.reps,
        )
        demand_stats = summary(demand)
        p95_ratio = demand_stats["p95_ms"] / solo_stats["p95_ms"]
        row = {
            "qd": qd,
            "delay_us": args.delay_us,
            "demand": demand_stats,
            "prefetch": summary(prefetch),
            "p95_ratio_vs_solo": p95_ratio,
            "within_budget": p95_ratio <= args.budget_p95,
        }
        configs.append(row)
        if row["within_budget"]:
            allowed_qd = qd
        print(
            f"qd={qd}: demand p95={demand_stats['p95_ms']:.3f} ms "
            f"ratio={p95_ratio:.3f}x "
            f"{'PASS' if row['within_budget'] else 'FAIL'}",
            flush=True,
        )

    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": "local laptop",
        "protocol": "O_DIRECT io_uring reads; userspace submit-to-completion observation",
        "demand_bytes": demand_bytes,
        "prefetch_bytes": prefetch_bytes,
        "delay_us": args.delay_us,
        "reps": args.reps,
        "p95_budget": args.budget_p95,
        "solo": solo_stats,
        "configs": configs,
        "gate_allowed_qd": allowed_qd,
        "policy": "admit prefetch only while the measured p95 ratio is within budget",
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"gate_allowed_qd={allowed_qd}")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
