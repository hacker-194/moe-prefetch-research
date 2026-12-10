# Experiment Status v0.10.0

**Repository:** moe-prefetch-research · **Version:** 0.10.0 · **Date:** 2026-12-10

## Summary

| Exp | Name | Status here | Dataset present | Harness present |
|---|---|---|---|---|
| E1 | NVMe characterization | complete (Dec 9) | yes | yes (`scripts/measure_contention.py`) |
| E2 | Mixed contention | data complete | yes, 30 pairs | **no** |
| E3 | Arrival interference | data complete + review | yes, 360 pairs | **no** |
| E4 | Multi-extent diagnostic | **not bundled** | **no** | **no** |
| DASA | Decision module | module present | 12 cells from E3 | replay **not bundled** |
| P1 | io_uring per-request bench | complete, Gate 1 pass — **paper evidence base** | `results/compute_over_memory/phase1` | yes |
| P2 | Real OLMoE baseline | complete, Gate 2 partial | `results/compute_over_memory/phase2` | yes |
| P3 | Low-rank expert analysis | complete, Gate 3 failed | `results/compute_over_memory/phase3` | yes |

## E1 — NVMe characterization

Device Lexar 512 GB NVMe (fw V1.19.B3), ext4, Linux 7.0.0-48-generic,
`O_DIRECT` + blocking `preadv`, 4 KiB aligned. 30 solo + 30 pair samples per
payload; payloads 256 KiB, 1, 2, 4, 16, 64, 128, 189 MiB.

| Anchor 189 MiB | Fresh (30) | Archived (7) |
|---|---:|---:|
| Solo median | 57.6531 ms | 57.7231 ms |
| Pair makespan median | 115.1320 ms | 115.1647 ms |
| Pair/solo | 1.997× | 1.995× |

Concurrent-reader sweep: 1/2/4/8 application reader threads at 256 KiB–64 MiB.
`qd` in the JSON means application threads, not NVMe hardware queue depth.
Limitations: single device/host/session; governor `powersave`; SSD internal cache
never flushed; solo always precedes pair within a repetition.

## E2 — Mixed contention (data only)

Workload D1 16 MiB @0 ms, P1 64 MiB @2 ms, D2 4 MiB @5 ms, P2 128 MiB @10 ms,
D3 16 MiB @15 ms. 30 paired trials, order 16 demand-only-first / 14 mixed-first.
Median paired mean-demand slowdown 4.6206× (bootstrap [4.1592, 6.9393]);
per-request median ratios D1 1.010×, D2 11.205×, D3 4.465×.

The measurement scripts are **not** in this artifact, so the raw JSON cannot be
regenerated here. Treat it as archived data.

## E3 — Arrival interference (data + independent review)

One 16 MiB demand at +10 ms; prefetch 16/64/128 MiB at −5/−1/+1/+5 ms; 12
configurations × 30 = 360 pairs; exactly 15/15 order per configuration, 180/180
global; paired demand extent equality checked.

| Prefetch | −5 ms | −1 ms | +1 ms | +5 ms |
|---|---:|---:|---:|---:|
| 16 MiB | 1.236× | 1.862× | 1.091× | 1.005× |
| 64 MiB | 4.149× | 1.468× | 1.135× | 1.002× |
| 128 MiB | 7.430× | 7.526× | 1.140× | 1.002× |

Tails are severe at +1 ms for 64/128 MiB (p95 5.0×/8.5×). Independent review:
bank sensitivity in some −1 ms cells; metadata/source mismatch on bank assignment;
SMART 43→46 °C with zero critical/media/error-log counts; bootstrap CIs are
per-configuration and not multiplicity-adjusted.

## E4 — not bundled

Earlier notes claimed three 30-repeat arms (rotating/fixed/longgap). **No E4 code
or dataset exists in this artifact.** Do not quote E4 numbers. See
`results/INVALIDATED.md` §4.

## DASA

`moe_offload/dasa.py` contains the exact-cell decision policy (12 cells from E3,
fail-closed on unknown cells, heuristic p95 product guard). Replay scenarios and
decision outputs are **not bundled**; no replay result is claimed.

## Paper

`latex/main.tex` (9 pp including references), `latex/workshop.tex` (4 pp), and
`latex/extabstract.tex` (2 pp) are built on the P1 per-request dataset in ATC 2027
anonymous review format (`acmart` v2.22, vendored in `latex/`). Tables
`latex/generated/p1_env.tex`, `p1_solo.tex`, `p1_qd.tex`, `p1_size.tex`,
`p1_budget.tex` and `p1_figure.tex` are generated from
`results/compute_over_memory/phase1/run_*.json` by `report_phase1.py`;
`scripts/check_paper.py` recomputes every row from the raw 10,400-row CSV.
The E1 equal-size pair protocol appears only as a contrast. No E2/E3/E4/DASA
result is quoted in the paper.

## Routing trace (workload characterization, not contention evidence)

`results/compute_over_memory/routing/` holds OLMoE-1B-7B router probabilities for
128 tokens over 15 layers (122,880 rows), captured with
`experiments/compute_over_memory/moe_probe.cpp` and validated by
`analyze_routing.py`: per-token probabilities sum to 1, the expert histogram is
non-uniform (max 401 vs mean 240 selections, 10.5 sd over uniform), top-1
probability averages 0.102, consecutive tokens share 2.86 of 8 experts (Jaccard
0.24), and adjacent layers share 1.00. A first capture from the top-k tensor was
rejected and is recorded in `results/INVALIDATED.md` §5. The trace has **not** been
replayed through the io_uring harness, so it supports no latency claim.

## Compute-over-memory study

- **P1 io_uring:** 10,400 per-request records, 11/11 checks. Solo random reads
  2.46 GB/s at 16 MiB; 4 MiB demand p50 1.96 ms solo → 19.7 ms (QD4) → 24.2 ms
  (QD8, p95 42.8 ms) with 16 MiB prefetches in flight.
- **P2 real model:** OLMoE-1B-7B-0924 Q4_K_M (3.92 GiB), CPU-only, mmap.
  PPL 7.698 (2 × 512-token WikiText-2), 8.9–22.3 tok/s, TPOT 45–112 ms,
  ~6.6 MB/token after load. Model is ~90% page-cache resident on 7 GiB RAM, so
  the <10% accounting gate is not claimed.
- **P3 low-rank deltas:** 768 SVDs; relative error 0.964/0.937/0.889/0.803 at
  rank 16/32/64/128. Hypothesis falsified for this model and extraction.
