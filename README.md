# What an In-Flight Prefetch Costs a Demand Read

**Consolidated research release v0.10.0 — 10 December 2026**

This release contains a paper built on the **per-request-timestamped io_uring
dataset**: 10,400 demand/prefetch reads on a Lexar NVMe, with demand latency measured
as a function of in-flight prefetch depth and demand size. It also retains the
December 9 equal-size pair characterization as a separate protocol, the 30-pair
Experiment 2 mixed-I/O data, the 360-pair Experiment 3 arrival-time data with
independent review, the exact-cell DASA decision-policy module, and the four-phase
compute-over-memory study (io_uring bench, OLMoE baseline, low-rank analysis).

> **Evidence boundary.** Experiments 2–4 are synthetic storage-I/O experiments, not traces captured from an MoE runtime. `preadv` invocation-to-return time includes userspace, syscall, kernel/block-layer, and device effects; it is not device-only latency. This repository does **not** contain a complete MoE serving runtime or a validated asynchronous DASA scheduler, and it does not demonstrate end-to-end MoE inference speedup. The DASA code is a decision-policy prototype only; it does not issue, defer, cancel, or prioritize real storage I/O.

> **Artifact boundary (v0.10.0).** The E2/E3 **measurement harnesses**, all **Experiment 4 code and datasets**, and all **DASA replay outputs** that earlier release notes describe are **not present in this artifact**. Their absence is recorded item by item in [`results/INVALIDATED.md`](results/INVALIDATED.md); no E4 or DASA-replay number may be quoted from this repository. What is present: E1/E2/E3 raw data and analyses, the paper, `moe_offload/dasa.py`, and the new compute-over-memory study.

## Manuscripts and submission status

The submission target is **ACM SIGOPS ATC 2027** (ACM SIGOPS Annual Technical
Conference, Rennes, France, 28 June – 1 July 2027; full paper deadline 19 January
2027, AoE; long papers up to 12 pages excluding references). All three documents
build with the vendored `latex/acmart.cls` (v2.22, 2026-11-24) in
`[sigplan,10pt,anonymous,review]` mode, `latex/ACM-Reference-Format.bst`, no
copyright block, and anonymous title/author metadata. Review mode prints line
numbers, as the call recommends. The main paper is 9 pages including references,
inside the 12-page budget; `workshop.tex` (4 pp) and `extabstract.tex` (2 pp) are
condensed derivatives of the same measurement, not separate submissions. The
repository has no remote configured and the submission has no DOI.

## Quick start and verification

Requirements: Python 3.10+ with `numpy`/`scipy`/`torch` for the new phase 3 analysis;
standard library only for the original checks. `nvme-cli` is optional for SMART
logs. LaTeX is needed only to rebuild the manuscripts.

```bash
python3 -m unittest discover -s tests -v      # 38 tests, 1 explicit skip
python3 scripts/rederive.py                   # regenerate tables + derived.json
python3 scripts/check_paper.py                # 266 artefact checks
python3 scripts/verify_all_results.py         # data structure + boundary report
bash scripts/verify_release.sh                # full pipeline, states NOT BUNDLED items
```

`scripts/check_paper.py` and `verify_all_results.py` validate bundled records,
provenance, source logic, and model arithmetic. They do not rerun SSD experiments
or prove causality/generalization.

## Current status

| Component | Status | Evidence |
|---|---|---|
| Full paper | 9-page per-request contention paper (references on p. 9); sources build | `latex/main.pdf`, `latex/main.tex` |
| Workshop paper / ext. abstract | 4-page / 2-page condensed versions | `latex/workshop.pdf`, `latex/extabstract.pdf` |
| Per-request io_uring dataset | 10,400 demand/prefetch records, 11/11 gate checks | `results/compute_over_memory/phase1/` |
| E1 NVMe characterization | Collected on one Lexar 512 GB NVMe | `results/contention_measured.json` |
| E2 mixed-I/O | 30 paired synthetic trials | `results/experiment2/` |
| E3 arrival-time sweep | 360 paired synthetic trials (12 × 30) | `results/experiment3/` |
| E3 independent review | Completed; bank/order caveats recorded | `results/experiment3/independent_review/` |
| E4 multi-extent diagnostic | **NOT BUNDLED** (code and data absent) | `results/INVALIDATED.md` |
| DASA decision module | Exact-cell prototype; no scheduler | `moe_offload/dasa.py` |
| DASA replay outputs | **NOT BUNDLED** | `results/INVALIDATED.md` |
| Compute-over-memory study | 4 phases run; Gate 3 hypothesis falsified | `results/compute_over_memory/FINAL_REPORT.md` |
| Paper tables | Generated from run JSON; rows re-derived from raw CSV by the checker | `latex/generated/p1_*.tex` |
| Real MoE routing traces | 15 layers × 128 tokens captured and validated (non-uniform, 5.95 bits, Jaccard 0.24); replayed nowhere yet | `results/compute_over_memory/routing/` |

## Experiment 1 — December 9 NVMe characterization

Device: Lexar 512 GB NVMe, firmware V1.19.B3; Linux `7.0.0-48-generic`; ext4;
4 KiB-aligned `O_DIRECT` + blocking `os.preadv`.

| Metric (189 MiB anchor) | Result |
|---|---:|
| Solo completion median | 57.6531 ms |
| Two-reader group makespan median | 115.1320 ms |
| Pair/solo ratio | 1.997× |
| Solo median-derived throughput | 3.4375 GB/s |
| Pair aggregate throughput | 3.4427 GB/s |
| Group-window-equivalent accounting rate | 1.7213 GB/s |

The paired measurement ends when both reads finish and does not provide individual
per-stream completion distributions. `V/T2(V)` is a group-window-equivalent
accounting rate, not an observed per-stream rate. The `QD` label in the JSON is
application-level concurrency, not NVMe hardware submission-queue depth.

## Experiment 2 — mixed-size synthetic demand/prefetch

Demand reads D1/D2/D3 (16/4/16 MiB at 0/5/15 ms); prefetch-like P1/P2 (64/128 MiB
at 2/10 ms). The independent review reports a median paired mean-demand
completion slowdown of 4.6206× (bootstrap [4.1592, 6.9393]); per-request median
service-time ratios D1 1.010×, D2 11.205×, D3 4.465×. Condition order was 16/14,
not exactly 15/15. One synthetic schedule on one device, not general MoE traffic.

## Experiment 3 — fixed-demand arrival-time sweep

One 16 MiB demand read at +10 ms paired with one 16/64/128 MiB prefetch at
−5/−1/+1/+5 ms; 12 configurations × 30 repetitions = **360 pairs**, exactly
15/15 condition order per configuration, 180/180 globally.

| Prefetch size | −5 ms | −1 ms | +1 ms | +5 ms |
|---|---:|---:|---:|---:|
| 16 MiB | 1.236× | 1.862× | 1.091× | 1.005× |
| 64 MiB | 4.149× | 1.468× | 1.135× | 1.002× |
| 128 MiB | 7.430× | 7.526× | 1.140× | 1.002× |

Some cells have severe tails (128 MiB at +1 ms: median 1.14×, p95 ~8.52×). Do not
call positive-offset prefetch universally harmless. Two fixed scratch banks were
used; the independent review found bank sensitivity in some −1 ms cells, and the
JSON's "alternated" bank metadata does not match the measured randomized-parity
source (see `results/experiment3/EXPERIMENT3_PROTOCOL_DEVIATIONS.md`).

## Compute-over-memory study

Four phases, each gated; full report in
[`results/compute_over_memory/FINAL_REPORT.md`](results/compute_over_memory/FINAL_REPORT.md).

1. **io_uring benchmark (Gate 1: pass).** C + `IOSQE_ASYNC`, `O_DIRECT`, 4 KiB
   aligned, 2 GiB written scratch, per-request IDs and timestamps. 10,400 records.
   Solo random reads plateau at 2.46 GB/s. A 4 MiB demand rises from 1.96 ms solo
   to 19.7 ms at QD4 and 24.2 ms at QD8 (p95 42.8 ms) with 16 MiB prefetches in
   flight — 10–20× tail inflation.
2. **Real OLMoE baseline (Gate 2: partial).** `allenai/OLMoE-1B-7B-0924` Q4_K_M,
   CPU-only, mmap from NVMe: **PPL 7.698** (2 × 512-token WikiText-2), 8.9–22.3
   generated tok/s, TPOT 45–112 ms. About 6.6 MB/token read after the 3.92 GB load,
   because the model is ~90% page-cache resident on a 7 GiB host; the <10%
   I/O+compute closure is therefore **not** demonstrable here.
3. **Low-rank expert deltas (Gate 3: failed).** 768 SVDs over `~/olmoe_experts`:
   relative Frobenius error of `W_e − mean(W)` is 0.964 / 0.937 / 0.889 / 0.803 at
   rank 16 / 32 / 64 / 128. Rank-64 residuals save 62% of bytes but discard most of
   the delta; the compute-over-memory hypothesis is falsified for this model and
   extraction. The extracted experts are 4-bit near-ternary (83% zeros), so the
   result is first a statement about that artifact.
4. **Report (Phase 4).** Crossover arithmetic, failure modes, and an explicit list
   of what was not run (routing traces, >2×RAM working set, hybrid runtime).

## DASA — Demand-Aware Storage Admission

`moe_offload/dasa.py` builds 12 exact calibration cells from Experiment 3 and
returns `ADMIT`/`DEFER`/`REJECT`. Unknown size/offset cells fail closed; no
interpolation or extrapolation. The guard multiplies empirical p95 service-time
ratios as a heuristic screen, not a joint-p95 prediction. The replay scripts and
their outputs are **not bundled**; no performance claim of any kind is made.

## Repository map

```text
configs/                          Model geometry and assumed roofline profiles
experiments/compute_over_memory/  io_uring bench, phase harnesses, checks, table generator
latex/                            Paper PDFs, LaTeX sources, generated tables
moe_offload/                      Analytical model plus DASA decision helper
results/analysis/                 E1 raw measurements and analysis
results/compute_over_memory/      New study: env, phase1–3 data, FINAL_REPORT.md
results/experiment2/              E2 data and review
results/experiment3/              E3 raw data, review, diagnostics
results/INVALIDATED.md            Invalidated / quarantined / unbundled ledger
scripts/                          Verification, derivation, build, manifest
tests/                            Unit tests
```

## Paper

The manuscript answers one question with per-request timestamps: what does an in-flight
prefetch cost the demand read behind it?

| Quantity | Measured |
|---|---:|
| 4 MiB demand, solo | 1.956 ms p50 (2.14 GB/s) |
| + one 16 MiB prefetch in flight | 4.87 ms p50 (2.49×) |
| + four 16 MiB prefetches in flight | 19.68 ms p50 (10.06×), p95 22.40 ms |
| + eight 16 MiB prefetches in flight | p95 42.80 ms (20.04×) |
| 256 KiB demand behind four prefetches | 13.96 ms p50 (31.35× solo) |
| Equal-size pair makespan, 4 MiB | 3.1491 ms (1.952×) |

The last row is the contrast the paper is built around: the group-makespan protocol on
the same drive implies concurrency is nearly free (aggregate throughput within 0.15% of
solo at 189 MiB), while the per-request records show the demand completing 6.2× later.
The admission model is therefore stated twice — once with the pair proxy
`T_2(V(B)/S) <= C_ref(B)`, which is a storage-feasibility screen, and once with the
measured contention factor `I(V(B)/S, q) * T_1(V(B)/S) <= C_ref(B)`.

Every table is emitted from `results/compute_over_memory/phase1/run_*.json` by
`experiments/compute_over_memory/report_phase1.py`; `scripts/check_paper.py`
independently recomputes the table rows from the raw 10,400-row CSV.

## Version

`0.10.0` — the paper is retargeted from the equal-size group-makespan protocol to the
per-request demand/prefetch dataset, and every claim in it is now backed by a request
record. E4 physical measurements, a validated routing predictor, an asynchronous
scheduler, and end-to-end MoE inference remain outstanding.
