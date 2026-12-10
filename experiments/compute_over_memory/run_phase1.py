#!/usr/bin/env python3
"""Phase 1: per-request-timestamped io_uring demand-vs-prefetch NVMe benchmark.

Every number written here comes from `uring_bench` request records (one CSV line
per request). No smoothing, no interpolation, no synthetic points.

Layout:
  results/compute_over_memory/scratch/phase1_2g.bin   >= 2 GiB O_DIRECT target
  results/compute_over_memory/env/*.json              hardware metadata
  results/compute_over_memory/phase1/run_*.json       summary + config + provenance
  results/compute_over_memory/phase1/requests_*.csv   per-request records
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BENCH = HERE / "uring_bench"
SCRATCH = ROOT / "results" / "compute_over_memory" / "scratch" / "phase1_2g.bin"
OUT = ROOT / "results" / "compute_over_memory" / "phase1"
SCRATCH_BYTES = 2 * 1024**3
KIB = 1024
MIB = 1024 * 1024

# (label, demand_bytes, prefetch_bytes, qd, delay_us, reps)
SOLO = [("solo", s, 0, 0, 0, 200) for s in (256 * KIB, 1 * MIB, 4 * MIB, 16 * MIB)]
QD_SWEEP = [("qd", 4 * MIB, 16 * MIB, q, 200, 150) for q in range(1, 9)]
SIZE_SWEEP = [("size", s, 16 * MIB, 4, 200, 150) for s in (256 * KIB, 1 * MIB, 4 * MIB, 16 * MIB)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_scratch() -> None:
    """Scratch must contain written blocks: reads of fallocate'd unwritten extents
    are zero-filled in memory and would fake absurd bandwidth."""
    SCRATCH.parent.mkdir(parents=True, exist_ok=True)
    marker = SCRATCH.with_suffix(".written")
    sig = str(SCRATCH_BYTES)
    if (SCRATCH.exists() and SCRATCH.stat().st_size == SCRATCH_BYTES
            and marker.exists() and marker.read_text().strip() == sig):
        return
    if SCRATCH.exists():
        SCRATCH.unlink()
    subprocess.run(["fallocate", "-l", str(SCRATCH_BYTES), str(SCRATCH)], check=True)
    subprocess.run(
        ["dd", "if=/dev/zero", f"of={SCRATCH}", "bs=1M", "count=2048",
         "oflag=direct", "conv=notrunc"],
        check=True, capture_output=True,
    )
    subprocess.run(["sync"], check=True)
    marker.write_text(sig + "\n")
    print(f"wrote {SCRATCH_BYTES} bytes to scratch {SCRATCH}")


def run_one(label: str, demand: int, prefetch: int, qd: int, delay_us: int, reps: int,
            tag: str) -> list[dict]:
    mode = "solo" if qd == 0 else "mixed"
    csv_path = OUT / f"requests_{tag}.csv"
    cmd = [
        str(BENCH), "--file", str(SCRATCH), "--mode", mode,
        "--solo-bytes", str(demand), "--reps", str(reps), "--warmup", "3",
        "--out", str(csv_path), "--seed", "20261210",
    ]
    if mode == "mixed":
        cmd += ["--prefetch-bytes", str(prefetch), "--qd", str(qd), "--delay-us", str(delay_us)]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{tag} failed ({p.returncode}): {p.stderr}")

    rows: list[dict] = []
    with csv_path.open() as f:
        body = [ln for ln in f if not ln.startswith("#")]
    reader = csv.DictReader(body, fieldnames=[
        "req_id", "rep", "role", "qd", "bytes", "offset",
        "t_submit_ns", "t_submit_done_ns", "t_complete_ns", "latency_ns"])
    for r in reader:
        r["demand_bytes"] = int(r["bytes"])
        r["qd"] = int(r["qd"])
        r["latency_ns"] = int(r["latency_ns"])
        r["role"] = r["role"]
        r["label"] = label
        r["tag"] = tag
        rows.append(r)
    return [{"argv": cmd, "wall_s": wall, "rows": rows, "stderr": p.stderr}][0]["rows"]


def pcts(xs: np.ndarray) -> dict:
    return {
        "n": int(xs.size),
        "p50_ms": float(np.percentile(xs, 50) / 1e6),
        "p95_ms": float(np.percentile(xs, 95) / 1e6),
        "p99_ms": float(np.percentile(xs, 99) / 1e6),
        "mean_ms": float(xs.mean() / 1e6),
        "min_ms": float(xs.min() / 1e6),
        "max_ms": float(xs.max() / 1e6),
    }


def main() -> int:
    if not BENCH.exists():
        print("build uring_bench first", file=sys.stderr)
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    ensure_scratch()

    ts = time.strftime("%Y%m%d_%H%M%S")
    env_json = subprocess.run(
        [sys.executable, str(HERE / "env_probe.py"), f"phase1_{ts}"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()

    all_rows: list[dict] = []
    configs: list[dict] = []
    for label, demand, prefetch, qd, delay, reps in SOLO + QD_SWEEP + SIZE_SWEEP:
        tag = f"{label}_d{demand}_p{prefetch}_q{qd}_u{delay}"
        rows = run_one(label, demand, prefetch, qd, delay, reps, tag)
        all_rows.extend(rows)
        configs.append({
            "label": label, "demand_bytes": demand, "prefetch_bytes": prefetch,
            "qd": qd, "delay_us": delay, "reps": reps, "tag": tag,
            "requests": len(rows), "wall_s": None,
        })
        dem = [r for r in rows if r["role"] == "demand"]
        d = pcts(np.array([r["latency_ns"] for r in dem], dtype=np.float64))
        print(f"{tag:52s} demand n={d['n']:4d} p50={d['p50_ms']:8.3f} p95={d['p95_ms']:8.3f} "
              f"p99={d['p99_ms']:8.3f} ms")

    # ---- write per-request CSV ----
    csv_path = OUT / f"requests_{ts}.csv"
    fields = ["tag", "label", "req_id", "rep", "role", "qd", "bytes", "offset",
              "t_submit_ns", "t_submit_done_ns", "t_complete_ns", "latency_ns"]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)

    # ---- summary ----
    summary: dict = {
        "phase": 1,
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "env_record": env_json,
        "bench_binary_sha256": sha256(BENCH),
        "bench_source_sha256": sha256(HERE / "uring_bench.c"),
        "scratch_file": str(SCRATCH),
        "scratch_bytes": SCRATCH.stat().st_size,
        "requests_csv": str(csv_path),
        "protocol": {
            "io": "io_uring IORING_OP_READ, O_DIRECT, 4 KiB aligned buffers/offsets",
            "timestamps": "CLOCK_MONOTONIC around io_uring_submit() and CQE observation",
            "latency_definition": "submit-invocation -> completion-observed (userspace); "
                                  "includes syscall, kernel, block layer, device",
            "device_timestamps": "not available; no block-layer trace captured",
            "condition_separation": "each configuration is a separate process run",
        },
        "solo": {},
        "qd_sweep": {},
        "size_sweep": {},
    }

    for row in configs:
        lab, dem_b, pre_b, qd = row["label"], row["demand_bytes"], row["prefetch_bytes"], row["qd"]
        dem = [r for r in all_rows if r["tag"] == row["tag"] and r["role"] == "demand"]
        lat = np.array([r["latency_ns"] for r in dem], dtype=np.float64)
        entry = {"demand_bytes": dem_b, "prefetch_bytes": pre_b, "qd": qd,
                 "delay_us": row["delay_us"], "demand": pcts(lat)}
        entry["gb_per_s_p50"] = float(dem_b / (np.percentile(lat, 50) / 1e9) / 1e9)
        if qd > 0:
            pre = [r for r in all_rows if r["tag"] == row["tag"] and r["role"] == "prefetch"]
            entry["prefetch"] = pcts(np.array([r["latency_ns"] for r in pre], dtype=np.float64))
            # how many prefetches were still in flight when the demand was submitted?
            by_rep: dict[int, dict] = {}
            for r in all_rows:
                if r["tag"] != row["tag"]:
                    continue
                g = by_rep.setdefault(int(r["rep"]), {"pre": [], "demand": None})
                if r["role"] == "prefetch":
                    g["pre"].append(r)
                else:
                    g["demand"] = r
            inflight = []
            for rep, g in by_rep.items():
                if g["demand"] is None:
                    continue
                inflight.append(sum(1 for r in g["pre"]
                                    if int(r["t_complete_ns"]) > int(g["demand"]["t_submit_ns"])))
            entry["prefetch_inflight_at_demand_submit_mean"] = float(np.mean(inflight)) if inflight else None
            entry["prefetch_inflight_fraction"] = float(np.mean(inflight) / qd) if inflight else None
        (summary["qd_sweep"] if lab == "qd" else
         summary["size_sweep"] if lab == "size" else summary["solo"])[
             f"d{dem_b}_p{pre_b}_q{qd}" if qd else f"d{dem_b}"] = entry

    # inflation vs solo baseline at same demand size
    base = {k: v["demand"] for k, v in summary["solo"].items()}
    for section in ("qd_sweep", "size_sweep"):
        for k, v in summary[section].items():
            b = base.get(f"d{v['demand_bytes']}")
            if b:
                v["inflation_p50"] = v["demand"]["p50_ms"] / b["p50_ms"]
                v["inflation_p95"] = v["demand"]["p95_ms"] / b["p95_ms"]
                v["inflation_p99"] = v["demand"]["p99_ms"] / b["p99_ms"]

    roles = {r["role"] for r in all_rows}
    summary["validity_checks"] = {
        "scratch_contains_written_blocks": SCRATCH.with_suffix(".written").exists(),
        "request_roles_present": sorted(roles),
        "all_requests_have_three_timestamps": all(
            int(r["t_submit_ns"]) > 0 and int(r["t_submit_done_ns"]) > 0
            and int(r["t_complete_ns"]) > 0 for r in all_rows),
        "all_sizes_4kib_aligned": all(int(r["bytes"]) % 4096 == 0 for r in all_rows),
        "all_offsets_4kib_aligned": all(int(r["offset"]) % 4096 == 0 for r in all_rows),
        "total_requests": len(all_rows),
    }

    out_json = OUT / f"run_{ts}.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nwrote {out_json}")
    print(f"wrote {csv_path} ({len(all_rows)} request records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
