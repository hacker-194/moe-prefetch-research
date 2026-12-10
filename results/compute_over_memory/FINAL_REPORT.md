# Compute-Over-Memory vs SSD-Resident MoE — Experimental Report

**Host:** Acer Nitro AN515-57, i5-11400H (6C/12T), 7.0 GiB RAM, GTX 1650 4 GB
(CPU-only torch build), Lexar 512 GB NVMe (fw V1.19.B3, PCIe 3.0 ×4 = 8 GT/s),
ext4, kernel 7.0.0-48-generic, governor `powersave`, 2.5 GiB swap in use during
Phase 1. SMART unavailable (permission denied).

Every number below traces to a file under `results/compute_over_memory/`. Nothing
is interpolated, smoothed, or extrapolated except where explicitly labelled
**derived**.

---

## Gate 1 — PASS

`results/compute_over_memory/phase1/` — 10,400 per-request records, 11/11 checks
pass (`experiments/compute_over_memory/check_phase1.py`).

Harness: C + io_uring (`IOSQE_ASYNC`), `O_DIRECT`, 4 KiB-aligned, 2 GiB scratch
with **written** blocks, per-request `request_id`/role/submit/submit-return/complete
timestamps. Timestamps are userspace (`CLOCK_MONOTONIC` around `io_uring_submit()`
and CQE observation), not NVMe device timestamps.

### Solo demand reads (n=200 each, random 4 KiB-aligned offsets)

| Payload | p50 | p95 | p99 | p50 GB/s |
|---:|---:|---:|---:|---:|
| 256 KiB | 0.445 ms | 0.529 | 0.553 | 0.59 |
| 1 MiB | 0.804 ms | 0.905 | 0.952 | 1.30 |
| 4 MiB | 1.956 ms | 2.135 | 2.325 | 2.14 |
| 16 MiB | 6.823 ms | 7.085 | 8.417 | 2.46 |

Random-offset pressure tops out at **2.46 GB/s** on this link, well under the
3.9 GB/s PCIe 3.0 ×4 line rate.

### Demand inflation with 16 MiB prefetches in flight (+200 µs stagger, n=150)

| QD | demand p50 | p95 | p99 | inflation p50 | prefetch in flight |
|---:|---:|---:|---:|---:|---:|
| 1 | 4.87 ms | 7.10 | 7.86 | 2.49× | 100% |
| 2 | 11.23 ms | 12.64 | 13.30 | 5.74× | 100% |
| 3 | 16.11 ms | 17.53 | 20.07 | 8.24× | 100% |
| 4 | 19.68 ms | 22.40 | 24.89 | 10.06× | 100% |
| 5 | 26.16 ms | 29.42 | 30.76 | 13.37× | 100% |
| 6 | 21.64 ms | 33.58 | 35.60 | 11.06× | 100% |
| 7 | 35.19 ms | 38.85 | 40.41 | 17.99× | 100% |
| 8 | 24.22 ms | 42.80 | 46.27 | 12.38× | 100% |

QD 6 and 8 medians are **lower** than QD 5/7 while p95 keeps rising: with 6
threads and 8 dev queues, completion order is not FIFO and the median is
scheduling-sensitive. Report the p95 column, not the median, as the tail cost.
At QD=4 the inflation reaches 10× for a demand of 1/4 the prefetch size.

Validity guards that mattered (both caught by a smoke run, both fixed):
`fallocate`-only files return unwritten extents from memory (4 MiB "read" in
0.1 ms); and without `IOSQE_ASYNC`, `io_uring_submit` executed the whole read
inline, so prefetches finished before the demand was issued.

---

## Gate 2 — PARTIAL (real model runs; the <10% accounting clause is NOT verified)

Model: `allenai/OLMoE-1B-7B-0924-GGUF`, Q4_K_M, 3.92 GiB, sha256 `f3ae25f6…`.
The user's cached `OLMoE-1B-7B-0125` and `Qwen1.5-MoE-A2.7B` had **no weights**
(config-only, 3.8 MB and 28 KB). The 0924 checkpoint is the same architecture
with a different training mix; this is a substituted model, not the 0125 one.
The fp32 checkpoint is 25.8 GiB and cannot be loaded in 7 GiB RAM.

`results/compute_over_memory/phase2/run_20261210_090536.json`:

| Run | prompt t/s | gen t/s | TPOT | NVMe bytes read |
|---|---:|---:|---:|---:|
| bench cold r0 | 13.32 | 8.91 | 112.2 ms | 697,950,208 |
| bench cold r1 | 26.31 | 22.27 | 44.9 ms | 602,708,992 |
| bench warm r0 | 10.62 | 14.66 | 68.2 ms | 545,121,280 |
| bench warm r1 | 10.69 | 17.59 | 56.8 ms | 558,634,496 |

- **Baseline quality:** PPL **7.698** on 2 × 512-token WikiText-2 chunks
  (`llama-perplexity`, greedy context, cold and warm both 7.698 exactly).
- **Speed:** 8.9–22.3 generated tok/s (TPOT 45–112 ms), 10.6–26.3 prompt tok/s.
- **Bytes:** 10.67 GB (cold) and 10.49 GB (warm) read for 1024 scored tokens.
  Subtracting the 3.92 GB model load → **~6.6 MB/token (derived)**, versus
  ~403 MB/token if all 128 expert slots (8 of 64 × 16 layers × 3.15 MB) were
  served cold from SSD. The model spends most of its life in page cache.
- **Why the 10% clause fails:** warm and cold label the same page-cache state in
  practice, and the measured TPOT varies 2.5× across repetitions of the same
  configuration. A <10% accounting closure is not demonstrable on a 7 GiB host
  where a 3.9 GiB model is ~90% cache-resident. Demonstrating it needs a working
  set >2× RAM (i.e. the 25.8 GiB fp32 model on ≥32 GiB).
- Routing logs (per-token expert IDs) were **not** captured: `build_moe_ffn`
  emits a symbolic graph, so IDs are only observable through a graph-execution
  callback that llama.cpp does not expose. The byte-derived expert count above is
  the substitute evidence, and it is labelled derived.
- `llama-cli` smoke run confirmed coherent generation at 6.6 tok/s before the
  bench runs; the 0924-base model is a base (non-instruct) checkpoint.

---

## Gate 3 — FAIL on accuracy (the hypothesis is falsified for OLMoE)

`results/compute_over_memory/phase3/analysis_*.json` — 16 layers × 4 sampled
experts × 3 matrices = **192 SVD measurements** per rank, on the pre-extracted
experts in `~/olmoe_experts`.

Base = layer-wise mean over all 64 experts; delta = `W_e − mean`. Relative
Frobenius reconstruction error of the delta:

| Rank | mean rel. error | median | p95 | residual bytes (fp16) | vs 3.15 MB full expert |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.964 | 0.968 | 0.975 | 295 KB | 9.4% |
| 32 | 0.937 | 0.942 | 0.951 | 590 KB | 18.8% |
| 64 | 0.889 | 0.894 | 0.906 | 1.18 MB | 37.5% |
| 128 | 0.803 | 0.809 | 0.824 | 2.36 MB | 75.0% |

For reference, a random matrix of this shape would give `sqrt(1 − r/1024)`:
0.992 / 0.984 / 0.968 / 0.935. Measured error is **below** random at every rank,
so there is real low-rank structure — but rank 128 still discards ~20% of the
delta energy nominally and **64% of the squared energy**. Low-rank expert deltas
around a shared base are not an accuracy-preserving substitute at any rank that
saves meaningful bytes.

**Caveat that could flip this result:** the extracted experts are 4-bit
two's-complement packed with 83% of weights at zero (nibble histogram
`{0: 83%, 1: 8.4%, 15: 8.5%}`, per-expert scalar ≈0.03–0.043). The decoding
convention was inferred from that histogram, not verified against the fp32
checkpoint, and the near-ternary sparsity is a property of that extraction, not
of OLMoE as published. Re-running on fp32 shards is required before treating
this as a statement about OLMoE itself.

---

## Crossover and accounting (derived from the two measurements above)

- Cold full-expert streaming: 403 MB/token ÷ 2.46 GB/s = **164 ms/token**.
- Dense expert FFN compute: 1.61 GFLOP/token; at ~36 GFLOP/s (from the 45 ms
  best TPOT with the model cached) = **45 ms/token**.
- Rank-64 delta apply: +151 MFLOP/token = **+4.2 ms/token**, and removes
  3.15 MB − 1.18 MB = 1.97 MB per expert slot per token.
- Measured TPOT sits between the two (45–112 ms) because the page cache absorbs
  most of the 403 MB.

So the arithmetic case for compute-over-memory is good (**~164 ms of I/O traded
for ~4 ms of extra compute**), and the accuracy case is the blocker: 0.89 relative
delta error at rank 64. On this hardware the I/O is also mostly hidden by page
cache, which removes the urgency of the trade entirely.

---

## What was NOT run (and why)

| Item | Status | Reason |
|---|---|---|
| Per-token expert routing trace | not captured | symbolic graph; needs a llama.cpp exec callback |
| Cold-cache accounting within 10% | not verified | working set (3.9 GB) fits 7 GiB RAM; 2.5× TPOT variance |
| End-to-end hybrid (base + reconstructed deltas) runtime | not built | Phase 3 accuracy gate failed first |
| fp32 expert SVD (0125 checkpoint) | not run | 25.8 GiB checkpoint; per-shard download ≈4.3 GB |
| Multi-device / thermal control | not run | single NVMe, governor `powersave`, no root for SMART |
| Block-layer traces | not run | no root (`trace-cmd` needs privileges) |

## Reproduction

```bash
cd experiments/compute_over_memory
gcc -O2 -Wall -Wextra -I third_party/liburing/usr/include uring_bench.c \
    third_party/liburing/usr/lib/x86_64-linux-gnu/liburing.a -o uring_bench
python3 run_phase1.py && python3 check_phase1.py && python3 report_phase1.py
python3 phase2_harness.py 6
python3 analyze_experts.py
```

Artifacts: 10,400 Phase 1 request rows, 6 Phase 2 runs, 1,536 Phase 3 SVD rows,
environment JSON per run, plus 2 GiB scratch and 3.92 GiB GGUF under
`results/compute_over_memory/`.
