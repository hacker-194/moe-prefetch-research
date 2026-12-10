# Limitations and Future Work

**Version:** 0.9.0 · **Date:** 2026-12-10

## Artifact boundary (read this first)

Present: E1/E2/E3 raw data and analyses, paper sources and PDFs, `moe_offload/dasa.py`,
and the new compute-over-memory study. **Absent:** every experiment harness, all
Experiment 4 code/data, and all DASA replay outputs. Absence is itemised in
`results/INVALIDATED.md`; no E4 or replay result may be quoted from this artifact.

## Hardware scope (all experiments)

- One Lexar 512 GB consumer NVMe (fw V1.19.B3), PCIe 3.0 ×4 (8 GT/s), one laptop.
- i5-11400H, 7.0 GiB RAM; GTX 1650 4 GB but a **CPU-only** torch build, so no GPU
  path was exercised.
- Governor `powersave`; 2.5–3.7 GiB swap in use during measurements; no thermal
  or background-load control; SMART unreadable without root.
- No enterprise SSD, no multi-drive array, no NVMe-oF.

## Measurement semantics

- `preadv` service time (E2/E3) and io_uring `submit→completion-observed` (Phase 1)
  both include userspace, syscall, block layer and device. Neither is device-only.
- No block-layer traces: queue placement is not observable.
- `O_DIRECT` bypasses the OS page cache; `POSIX_FADV_DONTNEED` is advisory; the
  SSD's internal DRAM/SLC cache is never flushed.
- "QD" in the E1 JSON is application reader threads, not NVMe submission-queue
  depth. Phase 1 uses real io_uring queue depth but with `IOSQE_ASYNC` io-wq
  workers, not polled queues.

## What the new study established

1. **io_uring benchmark (Gate 1, pass):** random 4 KiB-aligned reads plateau at
   2.46 GB/s; a 4 MiB demand is inflated 10.1× at QD4 and 12.4× median / 20× p95 at
   QD8 by in-flight 16 MiB prefetches. Two harness bugs were found and fixed before
   the run: unwritten extents faking bandwidth, and inline I/O inside `submit()`.
2. **Real OLMoE (Gate 2, partial):** Q4_K_M 3.92 GiB, CPU-only, mmap. PPL 7.698 on
   2×512-token WikiText-2; 8.9–22.3 tok/s; TPOT 45–112 ms; ~6.6 MB/token after load.
   The model is ~90% page-cache resident, so the <10% I/O+compute closure is **not**
   verified. Per-token expert IDs were **not** captured (symbolic graph).
3. **Low-rank expert deltas (Gate 3, failed):** relative Frobenius error 0.964 /
   0.937 / 0.889 / 0.803 at rank 16/32/64/128 over 768 SVDs. Compute-over-memory via
   shared base + low-rank delta is falsified for this model and extraction. The
   extracted experts are 4-bit near-ternary (83% zeros); decoding was inferred from
   the nibble histogram and never checked against fp32.

## Model assumptions (paper)

- Independent uniform top-k routing; empty expert cache; identical independent
  drives with balanced sharding; assumed GEMM/HBM rates (not measured).
- Linear log–log interpolation inside 256 KiB–198.18 MB; marked linear extrapolation
  above it; refusal below it.
- Roofline omits kernel launch, quantization, H2D, CPU scheduling and overlap.

## Statistical scope

- 30 repeats per condition in E1/E2/E3; 150–200 in Phase 1; bootstrap intervals are
  per-configuration and not multiplicity-adjusted.
- Single session per experiment; no day-to-day or cross-device replication.
- Phase 2 TPOT varies ~2.5× across repetitions of the same configuration on the same
  machine; treat any single run as a sample, not a constant.

## Future work, in priority order

1. **Working set >2× RAM** so cold-cache streaming and the <10% accounting gate are
   meaningful (fp32 OLMoE needs ≥32 GiB).
2. **Per-token routing capture** via a llama.cpp graph-execution callback, to measure
   `U(B)` instead of deriving it from bytes.
3. **Re-run low-rank SVD on fp32 shards** before accepting or generalising the
   falsification.
4. **Rebuild the missing harnesses** (E2/E3/E4/DASA replay) or move them to a release
   that ships them; do not cite their numbers from this artifact.
5. Multiple NVMe devices, fixed governor, SMART/thermal logging, block traces
   (requires root).

## What this artifact is, defensibly

A measurement-guided characterization of SSD read contention plus a transparent
admission model, with all bundled numbers reproducible from included files, and a
new gated compute-over-memory study whose central hypothesis was tested and
rejected. It is not a serving system, not an end-to-end speedup demonstration, and
not a validated scheduler.
