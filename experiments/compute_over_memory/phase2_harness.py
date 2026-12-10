#!/usr/bin/env python3
"""Phase 2: real OLMoE-1B-7B Q4_K_M inference from NVMe, with device byte accounting.

Two measurements per cache state:
  1. llama-bench  -> prompt-processing and token-generation throughput
  2. llama-perplexity on WikiText-2 -> quality, plus its own timing
Each is bracketed by /proc/diskstats counters so NVMe bytes read are measured,
not inferred. Cache state is controlled with posix_fadvise(DONTNEED) (no root).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "compute_over_memory" / "phase2"
DATA = ROOT / "results" / "compute_over_memory" / "data"
BIN = Path("/tmp/llama.cpp/build/bin")
GGUF = ROOT / "results" / "compute_over_memory" / "models" / "olmoe-q4_k_m.gguf"
WIKI = DATA / "wikitext-2-raw" / "wiki.test.raw"


def diskstats(dev: str = "nvme0n1") -> tuple[int, int]:
    for line in Path("/proc/diskstats").read_text().splitlines():
        f = line.split()
        if f[2] == dev:
            return int(f[5]) * 512, int(f[3])
    raise RuntimeError(f"{dev} not in /proc/diskstats")


def drop_cache(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def measured(cmd: list[str]) -> tuple[str, int, int, float]:
    b0, r0 = diskstats()
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.time() - t0
    b1, r1 = diskstats()
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {p.stderr[-1500:]}")
    return p.stdout + p.stderr, b1 - b0, r1 - r0, wall


def bench(tag: str, cold: bool, threads: int, reps: int = 1) -> dict:
    if cold:
        drop_cache(GGUF)
        time.sleep(0.5)
    out, nbytes, nops, wall = measured([
        str(BIN / "llama-bench"), "-m", str(GGUF), "-p", "32", "-n", "16",
        "-t", str(threads), "-r", str(reps), "-o", "json", "-ngl", "0",
    ])
    rows = json.loads(out[out.index("["):])
    pp = next(r for r in rows if r["n_prompt"] > 0 and r["n_gen"] == 0)
    tg = next(r for r in rows if r["n_gen"] > 0 and r["n_prompt"] == 0)
    return {
        "measurement": "llama-bench", "tag": tag, "cold": cold, "threads": threads,
        "prompt_tps": pp["avg_ts"], "generation_tps": tg["avg_ts"],
        "tpot_ms": 1000.0 / tg["avg_ts"], "ttft_ms": 1000.0 * pp["n_prompt"] / pp["avg_ts"],
        "nvme_bytes_read": nbytes, "nvme_read_ops": nops, "wall_s": wall,
    }


def perplexity(tag: str, cold: bool, threads: int, chunks: int = 2) -> dict:
    if cold:
        drop_cache(GGUF)
        time.sleep(0.5)
    out, nbytes, nops, wall = measured([
        str(BIN / "llama-perplexity"), "-m", str(GGUF), "-f", str(WIKI),
        "-c", "512", "--chunks", str(chunks), "-t", str(threads), "-ngl", "0",
        "--no-warmup",
    ])
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([\d.]+)", out)
    if not m:
        raise RuntimeError(f"no PPL parsed:\n{out[-1500:]}")
    return {
        "measurement": "llama-perplexity", "tag": tag, "cold": cold, "threads": threads,
        "ppl": float(m.group(1)), "chunks": chunks, "context": 512,
        "nvme_bytes_read": nbytes, "nvme_read_ops": nops, "wall_s": wall,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if not WIKI.exists():
        print(f"missing {WIKI}; run scripts/get-wikitext-2.sh", file=sys.stderr)
        return 2
    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    ts = time.strftime("%Y%m%d_%H%M%S")
    rows: list[dict] = []
    for cold in (True, False):
        for rep in range(2):
            r = bench(f"bench_{'cold' if cold else 'warm'}_r{rep}", cold, threads)
            rows.append(r)
            print(f"{r['tag']:22s} pp={r['prompt_tps']:6.2f} t/s tg={r['generation_tps']:6.2f} t/s "
                  f"TPOT={r['tpot_ms']:7.1f} ms bytes/token={r['nvme_bytes_read']/16:,.0f}")
    for cold in (True, False):
        r = perplexity(f"ppl_{'cold' if cold else 'warm'}", cold, threads)
        rows.append(r)
        print(f"{r['tag']:22s} PPL={r['ppl']:.3f} bytes/read={r['nvme_bytes_read']:,.0f}")

    summary = {
        "phase": 2,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gguf": str(GGUF), "gguf_bytes": GGUF.stat().st_size,
        "gguf_sha256": subprocess.run(["sha256sum", str(GGUF)], capture_output=True,
                                      text=True).stdout.split()[0],
        "corpus": str(WIKI), "corpus_bytes": WIKI.stat().st_size,
        "rows": rows,
        "protocol": {
            "cache_control": "cold: posix_fadvise(POSIX_FADV_DONTNEED) on GGUF before launch; "
                             "warm: no drop (page cache retained)",
            "bytes_source": "/proc/diskstats sectors read on nvme0n1 across the process",
            "timing_source": "llama-bench reported t/s; llama-perplexity reported PPL",
            "quantization": "Q4_K_M GGUF, mmap from ext4/NVMe, CPU-only (-ngl 0)",
        },
    }
    (OUT / f"run_{ts}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {OUT / f'run_{ts}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
