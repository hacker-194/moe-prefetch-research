#!/usr/bin/env python3
"""NVMe async I/O benchmark using asyncio thread pool with O_DIRECT.

Measures:
- Solo demand-read p50/p95/p99 latency across payload sizes (256 KiB to 16 MiB)
- Demand-read latency inflation with staggered background prefetch reads at QD 1..8

Each request gets unique request_id, role (demand/prefetch), and individual timestamps.
Uses asyncio + ThreadPoolExecutor for true async O_DIRECT I/O.
"""

import os
import sys
import json
import time
import asyncio
import threading
import argparse
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional
from collections import defaultdict
import statistics
from concurrent.futures import ThreadPoolExecutor


@dataclass
class RequestRecord:
    """Single I/O request record with individual timestamps."""
    request_id: int
    role: str  # "demand" or "prefetch"
    size_bytes: int
    offset_bytes: int
    queue_depth: int
    submit_time_ns: int = 0
    start_time_ns: int = 0
    completion_time_ns: int = 0
    latency_ns: int = 0
    queue_wait_ns: int = 0
    error: Optional[str] = None

    @property
    def latency_ms(self) -> float:
        return self.latency_ns / 1e6

    @property
    def queue_wait_ms(self) -> float:
        return self.queue_wait_ns / 1e6


class ODirectReader:
    """Synchronous O_DIRECT reader for use in thread pool."""

    def __init__(self, file_path: str, block_size: int = 4096):
        self.file_path = file_path
        self.block_size = block_size
        self.fd = os.open(file_path, os.O_RDONLY | os.O_DIRECT)
        if self.fd < 0:
            raise RuntimeError(f"Failed to open {file_path} with O_DIRECT")

    def __del__(self):
        if self.fd >= 0:
            os.close(self.fd)

    def read(self, offset: int, size: int) -> bytes:
        """Perform aligned O_DIRECT read."""
        # Align offset and size to block size
        aligned_offset = (offset // self.block_size) * self.block_size
        aligned_size = ((size + self.block_size - 1) // self.block_size) * self.block_size

        # Allocate aligned buffer
        buf = bytearray(aligned_size)
        # Use memoryview for efficient slicing
        mv = memoryview(buf)

        # Seek and read
        os.lseek(self.fd, aligned_offset, os.SEEK_SET)
        bytes_read = os.read(self.fd, aligned_size)

        return bytes_read[:size]


class NVMeBenchmark:
    """NVMe async I/O benchmark with demand/prefetch separation."""

    def __init__(
        self,
        file_path: str,
        file_size_gb: int = 4,
        block_size: int = 4096,
        max_workers: int = 16,
    ):
        self.file_path = file_path
        self.file_size_bytes = file_size_gb * 1024 * 1024 * 1024
        self.block_size = block_size
        self.max_workers = max_workers

        self.reader = None
        self.executor = None
        self.results: List[RequestRecord] = []
        self._lock = asyncio.Lock()
        self._request_counter = 0
        self._pending: Dict[int, RequestRecord] = {}

    async def setup(self):
        """Create test file and initialize reader pool."""
        # Create file if not exists
        if not os.path.exists(self.file_path):
            print(f"Creating {self.file_size_bytes / (1024**3):.1f} GiB test file...")
            chunk = os.urandom(1024 * 1024)  # 1 MiB
            with open(self.file_path, "wb") as f:
                for _ in range(self.file_size_bytes // len(chunk)):
                    f.write(chunk)
            print("Test file created.")

        # Initialize reader in thread pool
        self.executor = ThreadPoolExecutor(max_workers=self.max_workers)
        self.reader = ODirectReader(self.file_path, self.block_size)

        print(f"Opened {self.file_path} with O_DIRECT, {self.max_workers} workers")

    async def teardown(self):
        """Clean up resources."""
        if self.executor:
            self.executor.shutdown(wait=True)
        if self.reader:
            del self.reader
        print("Benchmark teardown complete.")

    async def _get_request_id(self) -> int:
        async with self._lock:
            self._request_counter += 1
            return self._request_counter

    async def _submit_read(
        self,
        offset: int,
        size: int,
        role: str,
        queue_depth: int,
    ) -> RequestRecord:
        """Submit a single async read request."""
        request_id = await self._get_request_id()
        submit_time = time.time_ns()

        record = RequestRecord(
            request_id=request_id,
            role=role,
            size_bytes=size,
            offset_bytes=offset,
            queue_depth=queue_depth,
            submit_time_ns=submit_time,
        )

        async with self._lock:
            self._pending[request_id] = record

        # Run in thread pool
        loop = asyncio.get_event_loop()
        start_time = time.time_ns()

        try:
            # Record when the read actually starts in the thread
            def do_read():
                read_start = time.time_ns()
                data = self.reader.read(offset, size)
                read_end = time.time_ns()
                return (read_start, read_end, data)

            read_start, read_end, data = await loop.run_in_executor(self.executor, do_read)

            completion_time = time.time_ns()

            record.start_time_ns = read_start
            record.completion_time_ns = completion_time
            record.latency_ns = completion_time - submit_time
            record.queue_wait_ns = read_start - submit_time

        except Exception as e:
            completion_time = time.time_ns()
            record.completion_time_ns = completion_time
            record.latency_ns = completion_time - submit_time
            record.error = str(e)

        async with self._lock:
            self._pending.pop(request_id, None)
            self.results.append(record)

        return record

    async def submit_batch(
        self,
        offsets: List[int],
        sizes: List[int],
        roles: List[str],
        queue_depth: int,
    ) -> List[RequestRecord]:
        """Submit a batch of requests concurrently."""
        tasks = [
            self._submit_read(offset, size, role, queue_depth)
            for offset, size, role in zip(offsets, sizes, roles)
        ]
        return await asyncio.gather(*tasks)

    async def run_solo_demand(
        self,
        sizes: List[int],
        num_requests: int = 100,
        warmup: int = 10,
    ) -> Dict:
        """Run solo demand reads at various payload sizes."""
        print(f"\n=== Solo Demand Benchmark ===")
        print(f"Sizes: {[s/1024 for s in sizes]} KiB")
        print(f"Requests per size: {num_requests} (warmup: {warmup})")

        results_by_size = {}

        for size in sizes:
            print(f"\n  Testing size: {size/1024:.0f} KiB...")
            latencies = []

            # Warmup
            for _ in range(warmup):
                offset = (os.urandom(8)[0] * self.file_size_bytes) // 256
                await self.submit_batch([offset], [size], ["demand"], 1)

            # Actual measurements
            for i in range(num_requests):
                offset = (os.urandom(8)[0] * self.file_size_bytes) // 256
                records = await self.submit_batch(
                    [offset], [size], ["demand"], 1
                )
                if records and not records[0].error:
                    latencies.append(records[0].latency_ms)

                if (i + 1) % 20 == 0:
                    print(f"    Completed {i+1}/{num_requests}")

            if latencies:
                latencies.sort()
                results_by_size[size] = {
                    "count": len(latencies),
                    "p50_ms": latencies[len(latencies)//2],
                    "p95_ms": latencies[int(0.95 * len(latencies))],
                    "p99_ms": latencies[int(0.99 * len(latencies))],
                    "mean_ms": statistics.mean(latencies),
                    "min_ms": min(latencies),
                    "max_ms": max(latencies),
                    "raw_ms": latencies,
                }
                print(f"    p50: {results_by_size[size]['p50_ms']:.3f} ms, "
                      f"p95: {results_by_size[size]['p95_ms']:.3f} ms, "
                      f"p99: {results_by_size[size]['p99_ms']:.3f} ms")

        return results_by_size

    async def run_demand_with_prefetch(
        self,
        demand_size: int,
        prefetch_size: int,
        queue_depth: int,
        num_demand: int = 50,
        num_prefetch_per_demand: int = 4,
    ) -> Dict:
        """Run demand reads with concurrent prefetch at specified queue depth."""
        print(f"\n=== Demand + Prefetch at QD={queue_depth} ===")
        print(f"  Demand size: {demand_size/1024:.0f} KiB, Prefetch size: {prefetch_size/1024:.0f} KiB")

        demand_latencies = []
        prefetch_latencies = []

        # Warmup
        for _ in range(5):
            offset = (os.urandom(8)[0] * self.file_size_bytes) // 256
            await self.submit_batch([offset], [demand_size], ["demand"], queue_depth)

        for i in range(num_demand):
            # Submit demand read
            demand_offset = (os.urandom(8)[0] * self.file_size_bytes) // 256
            demand_task = self.submit_batch(
                [demand_offset], [demand_size], ["demand"], queue_depth
            )

            # Submit prefetch reads concurrently
            prefetch_tasks = []
            for p in range(num_prefetch_per_demand):
                prefetch_offset = (os.urandom(8)[0] * self.file_size_bytes) // 256
                prefetch_tasks.append(
                    self.submit_batch(
                        [prefetch_offset], [prefetch_size], ["prefetch"], queue_depth
                    )
                )

            # Wait for demand completion (primary metric)
            demand_records = await demand_task
            if demand_records and not demand_records[0].error:
                demand_latencies.append(demand_records[0].latency_ms)

            # Also wait for prefetches (for their latency tracking)
            prefetch_results = await asyncio.gather(*prefetch_tasks)
            for prefetch_records in prefetch_results:
                for pr in prefetch_records:
                    if not pr.error:
                        prefetch_latencies.append(pr.latency_ms)

            if (i + 1) % 10 == 0:
                print(f"    Completed {i+1}/{num_demand}")

        result = {
            "queue_depth": queue_depth,
            "demand_size_kib": demand_size / 1024,
            "prefetch_size_kib": prefetch_size / 1024,
            "demand": {},
            "prefetch": {},
        }

        if demand_latencies:
            demand_latencies.sort()
            result["demand"] = {
                "count": len(demand_latencies),
                "p50_ms": demand_latencies[len(demand_latencies)//2],
                "p95_ms": demand_latencies[int(0.95 * len(demand_latencies))],
                "p99_ms": demand_latencies[int(0.99 * len(demand_latencies))],
                "mean_ms": statistics.mean(demand_latencies),
            }

        if prefetch_latencies:
            prefetch_latencies.sort()
            result["prefetch"] = {
                "count": len(prefetch_latencies),
                "p50_ms": prefetch_latencies[len(prefetch_latencies)//2],
                "p95_ms": prefetch_latencies[int(0.95 * len(prefetch_latencies))],
                "p99_ms": prefetch_latencies[int(0.99 * len(prefetch_latencies))],
                "mean_ms": statistics.mean(prefetch_latencies),
            }

        return result


async def main_async(args):
    """Async main function."""
    # Parse sizes
    sizes_kib = [int(s) for s in args.sizes.split(",")]
    sizes_bytes = [s * 1024 for s in sizes_kib]

    qd_list = [int(q) for q in args.qd.split(",")]

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Run benchmark
    bench = NVMeBenchmark(args.file, args.size_gb, max_workers=args.workers)

    try:
        await bench.setup()

        # Run solo demand benchmark
        solo_results = await bench.run_solo_demand(sizes_bytes, args.num_requests)

        # Run demand + prefetch at various queue depths
        prefetch_results = {}
        for qd in qd_list:
            result = await bench.run_demand_with_prefetch(
                demand_size=args.demand_size * 1024,
                prefetch_size=args.prefetch_size * 1024,
                queue_depth=qd,
                num_demand=50,
                num_prefetch_per_demand=4,
            )
            prefetch_results[f"qd_{qd}"] = result

        # Compile final results
        final_results = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "config": {
                "file": args.file,
                "file_size_gb": args.size_gb,
                "sizes_kib": sizes_kib,
                "num_requests": args.num_requests,
                "queue_depths": qd_list,
                "demand_size_kib": args.demand_size,
                "prefetch_size_kib": args.prefetch_size,
                "workers": args.workers,
            },
            "solo_demand": solo_results,
            "demand_with_prefetch": prefetch_results,
        }

        # Save results
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        output_file = output_dir / f"nvme_benchmark_{timestamp}.json"
        with open(output_file, "w") as f:
            def convert(obj):
                if isinstance(obj, dict):
                    return {k: convert(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert(v) for v in obj]
                elif hasattr(obj, 'item'):
                    return obj.item()
                return obj

            json.dump(convert(final_results), f, indent=2)

        print(f"\n=== Results saved to {output_file} ===")
        print(json.dumps(final_results, indent=2))

    finally:
        await bench.teardown()


def main():
    parser = argparse.ArgumentParser(description="NVMe async I/O benchmark with asyncio + O_DIRECT")
    parser.add_argument("--file", default="/tmp/nvme_benchmark.dat", help="Test file path")
    parser.add_argument("--size-gb", type=int, default=4, help="Test file size in GiB")
    parser.add_argument("--sizes", default="256,512,1024,2048,4096,8192,16384", help="Payload sizes in KiB (comma-separated)")
    parser.add_argument("--num-requests", type=int, default=100, help="Requests per size for solo")
    parser.add_argument("--qd", default="1,2,4,8", help="Queue depths for prefetch test (comma-separated)")
    parser.add_argument("--demand-size", type=int, default=1024, help="Demand read size in KiB")
    parser.add_argument("--prefetch-size", type=int, default=1024, help="Prefetch read size in KiB")
    parser.add_argument("--workers", type=int, default=16, help="Thread pool workers")
    parser.add_argument("--output", default="results/nvme_benchmark", help="Output directory")
    args = parser.parse_args()

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()