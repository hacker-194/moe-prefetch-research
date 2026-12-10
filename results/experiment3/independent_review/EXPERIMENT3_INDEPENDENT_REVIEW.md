# Independent review: Experiment 3 full 30-repeat dataset

## Integrity and protocol checks

- Dataset complete flag: `True`; raw pair records: **360**.
- Configurations: **12**, each with **30** paired repetitions.
- Every configuration has exactly 15 demand-only-first and 15 mixed-first pairs.
- Global condition order totals: `{"demand_only_first": 180, "mixed_first": 180}`.
- The paired demand read uses the same file extent/bank in the demand-only and mixed conditions for that pair.
- Read primitive: Linux `O_DIRECT` + blocking `os.preadv`, 4 KiB-aligned buffers/offsets.
- Primary measure is blocking `preadv` call duration; this includes userspace/kernel/block-layer/device effects and is not device-only latency.

## Per-configuration results

| Prefetch | Offset | n | Median slowdown | Bootstrap 95% CI | p95 | >2× count | Median overlap |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 MiB | -5 ms | 30 | 1.236× | [1.226, 1.268] | 1.352× | 0/30 | 1.78 ms |
| 16 MiB | -1 ms | 30 | 1.862× | [1.541, 1.889] | 1.971× | 1/30 | 7.63 ms |
| 16 MiB | +1 ms | 30 | 1.091× | [1.039, 1.236] | 2.115× | 6/30 | 6.62 ms |
| 16 MiB | +5 ms | 30 | 1.005× | [0.999, 1.013] | 1.133× | 0/30 | 1.99 ms |
| 64 MiB | -5 ms | 30 | 4.149× | [4.031, 4.170] | 4.390× | 30/30 | 21.72 ms |
| 64 MiB | -1 ms | 30 | 1.468× | [1.459, 4.594] | 4.893× | 12/30 | 10.30 ms |
| 64 MiB | +1 ms | 30 | 1.135× | [1.065, 1.222] | 5.001× | 8/30 | 6.75 ms |
| 64 MiB | +5 ms | 30 | 1.002× | [0.999, 1.006] | 1.055× | 0/30 | 1.96 ms |
| 128 MiB | -5 ms | 30 | 7.430× | [6.808, 7.615] | 8.093× | 30/30 | 45.74 ms |
| 128 MiB | -1 ms | 30 | 7.526× | [2.340, 8.129] | 8.535× | 20/30 | 50.33 ms |
| 128 MiB | +1 ms | 30 | 1.140× | [1.084, 1.339] | 8.520× | 7/30 | 6.76 ms |
| 128 MiB | +5 ms | 30 | 1.002× | [0.997, 1.005] | 1.035× | 0/30 | 1.96 ms |

## What the data support

1. When 64 MiB and 128 MiB prefetch-like reads are scheduled 5 ms before the fixed demand read, median demand service-time slowdowns are large and stable in this run (4.149× and 7.430×, respectively).
2. The 16 MiB prefetch at -5 ms has a smaller median effect (1.236×). This supports a size-dependent effect under this particular earlier-arrival condition.
3. At +5 ms, median effects are near 1.0× for all sizes. At +1 ms, medians remain modest (about 1.09–1.14×), but p95 tails are large for 64/128 MiB. Do not describe post-demand prefetch as harmless; the tail data show occasional large slowdowns.
4. At -1 ms, the 64 MiB group is notably heterogeneous: 15 pairs per condition order split, with medians of 4.607× for demand-only-first versus 1.462× for mixed-first. The bootstrap CI for the pooled median is correspondingly wide.
5. For 128 MiB at -1 ms, the pooled median is 7.526×, but its bootstrap interval is wide [2.340, 8.129], reflecting a mixture of low- and high-slowdown repetitions.

## Important interpretation limits

- The experiment demonstrates synthetic storage-I/O behaviour on one Lexar NVMe host, not MoE inference performance.
- `preadv` service time spans syscall entry to return. It is not a pure NVMe device service-time measurement.
- Syscall overlap is measured at the userspace syscall interval; it does not reveal block-layer/NVMe queue position or prove a specific scheduling mechanism.
- `O_DIRECT` bypasses the OS page cache but does not flush the SSD internal cache. The two paired conditions reuse the same demand file extent and are separated by only the configured condition gap. Carryover from the first condition remains a possible influence.
- The protocol metadata says the bank is alternated by pair repetition, but the source code chooses `bank_index = (rep_index + rng.randrange(2)) % 2`; this is randomized with a parity component, not strict alternation. The raw bank index must be treated as a recorded covariate.
- The 384 MiB scratch file has two fixed banks. Bank medians differ markedly for some -1 ms configurations (see `bank_effects_by_configuration.csv`), so physical-region effects may contribute to heterogeneity.
- The machine used the `powersave` CPU governor on all 12 logical CPUs. The SMART temperature rose from 43°C to 46°C; critical warnings, media errors, error-log entries, and thermal-management transition counters remained zero.
- Bootstrap intervals are descriptive per-configuration intervals. There are 12 comparisons; they are not family-wise multiplicity-adjusted. Marginal size/offset summaries pool other factors and should remain descriptive.

## Key diagnostics

- Median dispatch lateness for the mixed demand syscall: **0.091 ms**; p95 **0.144 ms**. This is small relative to the tens-of-milliseconds service times in the strongest slowdown groups.
- Raw pooled Spearman correlation of syscall overlap and slowdown: rho=0.870, p=9.72e-112. This pooled correlation is confounded by the deliberately varied size/offset configurations and must not be interpreted causally.

## Recommended next experiment

Do not immediately build DASA from these medians. Run a targeted follow-up that diagnoses bank/cache and scheduler effects:
1. Use a much larger scratch working set (several GiB) and multiple independently selected, 4 KiB-aligned extents; rotate and counterbalance extent assignment between baseline and mixed conditions.
2. Strictly balance both condition order and bank/extent assignment within every configuration; correct the protocol metadata to match the implementation.
3. Keep a fixed CPU governor and record CPU frequency/load, NVMe temperature before/after each block, and background disk activity.
4. Capture Linux block request issue/complete tracepoints for a subset of runs (e.g. `block:block_rq_issue` and `block:block_rq_complete`) to separate syscall duration from block-layer/device timing.
5. Re-run the most informative conditions first: 16/64/128 MiB at -5 ms, -1 ms, +1 ms, and +5 ms, with at least 30 paired repetitions after the protocol correction.
6. Only after the timing mechanism is understood, fit a predictive model and evaluate it on held-out repetitions/configurations.

## Bottom line

**The dataset provides strong evidence that large prefetch-like reads submitted before a demand read can substantially increase the demand syscall service time in this synthetic workload.** The most consistent cases are 64 MiB at -5 ms (median 4.149×; all 30 ratios above 2×) and 128 MiB at -5 ms (median 7.430×; all 30 above 2×). However, high variability at some -1 ms and +1 ms conditions, bank-region differences, internal-cache carryover, and lack of device-level traces mean the mechanism is not yet isolated. This is a solid basis for a follow-up diagnostic experiment, not yet a validated DASA policy or real-MoE performance claim.
