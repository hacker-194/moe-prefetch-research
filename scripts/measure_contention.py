#!/usr/bin/env python3
"""Re-measure solo/pair NVMe completion times and a fixed-size queue-depth matrix.

This is an OPTIONAL physical experiment. It requires Linux O_DIRECT support and an SSD. The
checked-in ``results/contention_measured.json`` is the archived source dataset and is never
overwritten by this script. The default output is ``results/contention_recheck.json``.

Important cache distinction: POSIX_FADV_DONTNEED advises the kernel to evict file pages from the
OS page cache. It does NOT flush the SSD controller's internal cache. This script reports that
limitation explicitly.

The pair experiment uses two worker threads synchronized on a start event, so the timed interval
begins immediately before both reads are released. This is a methodological improvement over the
archived benchmark; fresh results should be compared with the archived baseline rather than silently
replacing it.

Example:
    python scripts/measure_contention.py --repeats 7 --output results/contention_recheck.json
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache"
DEFAULT_FILE = CACHE / "contention_recheck.bin"
ARCHIVED_OUT = (ROOT / "results" / "contention_measured.json").resolve()
DEFAULT_OUT = ROOT / "results" / "contention_recheck.json"

ALIGN = 4096
MIB = 1 << 20
MIXTRAL_TOP2_BYTES = 198_180_864
PAYLOADS = [256 << 10, MIB, 2 * MIB, 4 * MIB, 16 * MIB, 64 * MIB, 128 * MIB, MIXTRAL_TOP2_BYTES]
QUEUE_DEPTHS = [1, 2, 4, 8]
QUEUE_CHUNKS = [256 << 10, MIB, 2 * MIB, 4 * MIB, 16 * MIB, 64 * MIB]
FILE_BYTES = 640 * MIB


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def fmt(nbytes: int) -> str:
    return f"{nbytes / 1024:.0f} KiB" if nbytes < MIB else f"{nbytes / MIB:.0f} MiB"


def build_file(path: Path, file_bytes: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == file_bytes:
        return
    print(f"Creating {file_bytes / MIB:.0f} MiB scratch file: {path}")
    block = os.urandom(MIB)
    with path.open("wb") as handle:
        for _ in range(file_bytes // MIB):
            handle.write(block)
    require(path.stat().st_size == file_bytes, "scratch-file size check failed")


def aligned_buffer(nbytes: int) -> tuple[ctypes.Array[Any], int]:
    raw = ctypes.create_string_buffer(nbytes + ALIGN)
    address = ctypes.addressof(raw)
    return raw, address + ((-address) % ALIGN)


def read_at(fd: int, address: int, nbytes: int, offset: int) -> None:
    buffer = (ctypes.c_char * nbytes).from_address(address)
    received = os.preadv(fd, [buffer], offset)
    if received != nbytes:
        raise OSError(f"short read: {received}/{nbytes} bytes at offset {offset}")


def advise_drop_os_page_cache(fd: int) -> None:
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)


def timed_concurrent_reads(
    fd: int,
    buffers: list[tuple[int, int]],
    offsets: list[int],
) -> float:
    """Time from synchronized release until every equal-size read has completed."""
    if len(buffers) != len(offsets) or not buffers:
        raise ValueError("buffers and offsets must have the same non-zero length")

    ready = threading.Barrier(len(buffers) + 1)
    start = threading.Event()
    errors: list[BaseException] = []

    def worker(address: int, nbytes: int, offset: int) -> None:
        try:
            ready.wait()
            start.wait()
            read_at(fd, address, nbytes, offset)
        except BaseException as exc:  # noqa: BLE001 - captured and re-raised in main thread
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(address, nbytes, offset), daemon=True)
        for (nbytes, address), offset in zip(buffers, offsets, strict=True)
    ]
    for thread in threads:
        thread.start()
    ready.wait()
    start_time = time.perf_counter()
    start.set()
    for thread in threads:
        thread.join()
    elapsed_ms = (time.perf_counter() - start_time) * 1e3
    if errors:
        raise RuntimeError(f"concurrent read failed: {errors[0]}") from errors[0]
    return elapsed_ms


def measure_one(fd: int, nbytes: int, repeats: int) -> dict[str, Any]:
    raw_one, address_one = aligned_buffer(nbytes)
    raw_two_a, address_two_a = aligned_buffer(nbytes)
    raw_two_b, address_two_b = aligned_buffer(nbytes)
    offsets_pair = [0, nbytes]

    # Prime file metadata/path, then advise the kernel to drop its cache before each timed sample.
    read_at(fd, address_one, nbytes, 0)
    solo_times: list[float] = []
    pair_times: list[float] = []
    for _ in range(repeats):
        advise_drop_os_page_cache(fd)
        solo_times.append(timed_concurrent_reads(fd, [(nbytes, address_one)], [0]))
        advise_drop_os_page_cache(fd)
        pair_times.append(
            timed_concurrent_reads(
                fd,
                [(nbytes, address_two_a), (nbytes, address_two_b)],
                offsets_pair,
            )
        )

    solo_median = statistics.median(solo_times)
    pair_median = statistics.median(pair_times)
    del raw_one, raw_two_a, raw_two_b
    return {
        "bytes": nbytes,
        "solo_ms": round(solo_median, 4),
        "pair_ms": round(pair_median, 4),
        "solo_min_ms": round(min(solo_times), 4),
        "solo_max_ms": round(max(solo_times), 4),
        "pair_min_ms": round(min(pair_times), 4),
        "pair_max_ms": round(max(pair_times), 4),
        "inflation": round(pair_median / solo_median, 4),
        "solo_gbps": round(nbytes / (solo_median / 1000.0) / 1e9, 4),
        "pair_group_window_equivalent_gbps": round(nbytes / (pair_median / 1000.0) / 1e9, 4),
        "pair_aggregate_gbps": round(2.0 * nbytes / (pair_median / 1000.0) / 1e9, 4),
        "solo_samples_ms": [round(value, 4) for value in solo_times],
        "pair_samples_ms": [round(value, 4) for value in pair_times],
    }


def measure_queue_depth(fd: int, chunk_bytes: int, depth: int, repeats: int) -> dict[str, Any]:
    keepalive_and_addresses = [aligned_buffer(chunk_bytes) for _ in range(depth)]
    buffers = [(chunk_bytes, address) for _, address in keepalive_and_addresses]
    offsets = [index * chunk_bytes for index in range(depth)]
    read_at(fd, buffers[0][1], chunk_bytes, offsets[0])
    samples: list[float] = []
    for _ in range(repeats):
        advise_drop_os_page_cache(fd)
        samples.append(timed_concurrent_reads(fd, buffers, offsets))
    del keepalive_and_addresses
    median_ms = statistics.median(samples)
    return {
        "chunk_bytes": chunk_bytes,
        "concurrent_reader_threads": depth,
        "qd": depth,
        "ms": round(median_ms, 4),
        "ms_min": round(min(samples), 4),
        "ms_max": round(max(samples), 4),
        "gbps": round(depth * chunk_bytes / (median_ms / 1000.0) / 1e9, 4),
        "samples_ms": [round(value, 4) for value in samples],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7, help="samples per point (default: 7)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT, help="new JSON output path")
    parser.add_argument("--scratch-file", type=Path, default=DEFAULT_FILE)
    parser.add_argument("--force", action="store_true", help="allow replacing a non-archived output")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.repeats < 3:
        raise SystemExit("use at least three repeats")
    output = args.output.resolve()
    if output == ARCHIVED_OUT:
        raise SystemExit(
            "refusing to overwrite the archived reference dataset; write a recheck file and compare it"
        )
    if output.exists() and not args.force:
        raise SystemExit(f"{output} already exists; pass --force to replace it")
    if FILE_BYTES < max(2 * max(PAYLOADS), max(QUEUE_DEPTHS) * max(QUEUE_CHUNKS)):
        raise SystemExit("scratch file too small for requested measurements")

    build_file(args.scratch_file, FILE_BYTES)
    fd = os.open(args.scratch_file, os.O_RDONLY | os.O_DIRECT)
    try:
        print(f"Measuring synchronized solo/pair reads ({args.repeats} repeats per payload)")
        curve = []
        for payload in PAYLOADS:
            row = measure_one(fd, payload, args.repeats)
            curve.append(row)
            print(
                f"  {fmt(payload):>9}: solo={row['solo_ms']:.3f} ms, "
                f"pair={row['pair_ms']:.3f} ms, inflation={row['inflation']:.2f}x, "
                f"group-window-equivalent={row['pair_group_window_equivalent_gbps']:.2f} GB/s"
            )
            require(0.01 < row["solo_gbps"] < 20.0, f"implausible solo rate at {fmt(payload)}")
            require(row["inflation"] > 0, f"invalid pair completion at {fmt(payload)}")

        print("Measuring fixed-size queue-depth matrix")
        qd_rows = []
        for chunk in QUEUE_CHUNKS:
            for depth in QUEUE_DEPTHS:
                row = measure_queue_depth(fd, chunk, depth, args.repeats)
                qd_rows.append(row)
                print(f"  {fmt(chunk):>9} QD={depth}: {row['gbps']:.2f} GB/s")
    finally:
        os.close(fd)

    anchor = next(row for row in curve if row["bytes"] == MIXTRAL_TOP2_BYTES)
    result = {
        "schema_version": 2,
        "measurement_label": "fresh synchronized remeasurement; not the archived paper baseline",
        "device_note": "record the SSD model, firmware, OS, kernel, filesystem and host link before publication",
        "method": {
            "io": "O_DIRECT preadv, 4 KiB-aligned buffers and offsets",
            "pair_start": "worker threads wait on a synchronization barrier/event before timed release",
            "cache_advice": "POSIX_FADV_DONTNEED advises the OS page cache; SSD internal cache is not flushed",
            "repeats": args.repeats,
            "timing": "wall time from release until all reads in the group finish",
        },
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "file_bytes": FILE_BYTES,
            "scratch_file": str(args.scratch_file),
        },
        "payload_bytes": MIXTRAL_TOP2_BYTES,
        "payload_curve": curve,
        "queue_depth_matrix": qd_rows,
        "anchor": anchor,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote fresh remeasurement to {output}")
    print("Archived paper data were not changed; compare both JSON files before adopting new values.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
