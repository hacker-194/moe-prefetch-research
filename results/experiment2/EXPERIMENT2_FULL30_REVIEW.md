# Experiment 2 — Full 30-repeat raw-data review

## Scope

Input: `experiment2_full30_bundle.zip` (30 paired trials, raw request-level timestamps, analysis code, workload definition).

Device: Lexar 512GB SSD / firmware V1.19.B3; /dev/nvme0n1p2 ext4 /; kernel 7.0.0-48-generic; Python 3.14.4.

Workload: synthetic five-request schedule (D1=16 MiB at 0 ms, P1=64 MiB at 2 ms, D2=4 MiB at 5 ms, P2=128 MiB at 10 ms, D3=16 MiB at 15 ms). This is not a real MoE routing trace.

## Headline result

The analyzer's primary statistic is the per-trial arithmetic mean of the three demand completion-from-arrival times, followed by the mixed/control ratio. Across 30 paired trials:

- Median paired mean-demand slowdown: **4.6206×**
- 95% paired bootstrap interval: **[4.1592, 6.9393]**
- Median of trial mean demand latency, demand-only: **5.573 ms**
- Median of trial mean demand latency, mixed: **25.457 ms**

This is a large effect for this one synthetic schedule and this one SSD. It is not evidence of a 4.62× slowdown for all MoE demand traffic.

## Completion latency and `preadv` service-time decomposition

The raw file records:
- `dispatch_lateness_ms`: scheduled arrival to the actual user-space `preadv` invocation.
- `service_time_ms`: `preadv` invocation to return.
- `completion_from_arrival_ms`: scheduled arrival to completion.

The service time is a syscall-to-return measurement. It includes user/kernel/syscall/block-layer/device effects and is **not** device-only latency or a direct NVMe hardware queue-wait measurement.

| Demand | Size | Baseline median service | Mixed median service | Median paired service ratio | Baseline median completion | Mixed median completion | Median paired completion ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| D1 | 16 MiB | 6.651 ms | 6.702 ms | 1.007× | 6.677 ms | 6.736 ms | 1.010× |
| D2 | 4 MiB | 3.123 ms | 35.510 ms | 11.605× | 3.172 ms | 35.575 ms | 11.205× |
| D3 | 16 MiB | 6.905 ms | 31.128 ms | 4.508× | 6.983 ms | 31.196 ms | 4.465× |

Exploratory percentile-bootstrap intervals for the median paired **service-time** ratio:
- D1: [0.948, 1.054]
- D2: [10.707, 12.849]
- D3: [3.867, 7.998]

The median paired ratio of the per-trial arithmetic mean demand **service times** is **4.6515×** (bootstrap 95% interval [4.1923, 6.9964]).

Median dispatch lateness was small relative to the multi-millisecond service times:
- D1: 0.014 ms baseline; 0.069 ms mixed.
- D2: 0.068 ms baseline; 0.069 ms mixed.
- D3: 0.082 ms baseline; 0.070 ms mixed.

Thus the measured increase is predominantly inside the blocking `preadv` call, not explained by user-space dispatch lateness alone. It still cannot be separated into Linux block scheduling versus NVMe device service without block/NVMe tracing.

## Randomization and order-effect check

Condition order counts:
- Demand-only then mixed: 16 trials.
- Mixed then demand-only: 14 trials.

Physical bank assignment is counterbalanced within order:
- Demand-first: 8/8 trials across the two mixed-bank offsets.
- Mixed-first: 7/7 trials across the two mixed-bank offsets.

By order, the median paired aggregate completion slowdown was:
- Demand-only first: **4.196×** (n=16).
- Mixed first: **6.939×** (n=14).

The mixed-condition median trial-mean latency was 22.610 ms when it ran second, versus 39.146 ms when it ran first. An exploratory two-sided Mann–Whitney comparison of the paired slowdown ratios gives p=0.140. This is not conclusive evidence of an order effect, but the size of the descriptive difference warrants follow-up controls (warm-up/steady-state policy, inter-condition cooldown, temperature and power-state logging).

The condition order was randomized, but it was not exactly 15/15 balanced. The actual 16/14 split must be reported, not described as perfectly balanced.

## What the request pattern suggests (hypothesis only)

The fixed workload schedules D1 at 0 ms, before P1 at 2 ms; D2 at 5 ms, while P1 is already active; and D3 at 15 ms, after P2 has been issued at 10 ms. This coincides with:
- D1: little/no observed service-time inflation.
- D2: large service-time inflation.
- D3: substantial service-time inflation.

This pattern motivates testing whether arrival into an already-contended device affects a demand read differently from a demand read submitted first. However, request size and arrival position are coupled in this fixed workload (D2 is 4 MiB; D1 and D3 are 16 MiB). The present experiment cannot isolate arrival-time effects from size, request order, and SSD scheduling policy.

## Limitations

1. Synthetic workload, not a trace from a MoE runtime.
2. One SSD model and one host; no cross-device generalization.
3. Two additional prefetch-like reads are simply blocking reader threads; no prefetch controller, deadline policy, or demand priority is implemented.
4. `preadv` service time includes software, kernel, block-layer, and device effects. No NVMe hardware queue-wait or individual block-request timestamps are collected.
5. `O_DIRECT` bypasses the ordinary page cache, but neither it nor `POSIX_FADV_DONTNEED` flushes the SSD's internal cache.
6. Conditions run sequentially within each pair without an explicit steady-state reset/cooldown; order-stratified differences should be investigated.
7. The workload has one fixed arrival/size pattern. D1/D2/D3 position, arrival, size, and prefetch overlap are not independently randomized.

## Defensible conclusion

For this Lexar 512GB NVMe, this host, and this synthetic five-request schedule, adding two staggered larger prefetch-like reads was associated with substantially longer blocking-read service times for D2 and D3, while D1 was approximately unchanged. The median paired aggregate demand completion-from-arrival slowdown was 4.62×. The increase is not explained by user-space dispatch lateness alone.

This is a strong motivation for a controlled follow-up study. It does **not** yet establish a general MoE inference slowdown or validate a demand-aware scheduler.

## Next experiment required

Do not jump directly to a learned controller. First run a factorial mixed-I/O study:
- Keep each demand size fixed while varying its arrival relative to prefetch start (before, just before, during, and after an in-flight prefetch).
- Independently vary prefetch size (e.g. 16, 64, 128 MiB) and count (0, 1, 2).
- Include same-size controls and demand-only controls.
- Randomize and counterbalance condition order; use an explicit warm-up/settling protocol and log SSD temperature/power state if available.
- Record per-request start, `preadv` service, completion, and (if feasible) block-layer/NVMe tracepoints.
- Report per-trial paired results and confidence intervals; keep synthetic results separate from future MoE trace replay.

This isolates the effect of arrival/concurrency from the current workload's request-size and position confounds.


## Additional timing-overlap diagnostic (derived from the raw timestamps)

The benchmark's user-space `preadv` invocation/completion intervals were compared to the two prefetch-like `preadv` intervals in each mixed-condition trial. The union of temporal overlap with either prefetch-like read was:

| Demand | Median prefetch-overlap time | Median fraction of demand `preadv` service interval | Median prefetch reads already active at demand submission |
|---|---:|---:|---:|
| D1 | 4.666 ms | 0.700 | 0 |
| D2 | 35.510 ms | 1.000 | 1 |
| D3 | 31.128 ms | 1.000 | 2 |

This is a descriptive alignment with the latency pattern: D1 is submitted before P1, while D2 and D3 are submitted after one or two prefetch-like calls have started. D1 still overlaps a substantial fraction of its service interval but is not slowed. Therefore, simple interval overlap is not enough to explain the effect; queue position / arrival relative to already-running reads is a plausible hypothesis.

This diagnostic is computed from userspace syscall intervals only. It does not reveal the exact block-layer request submission order, NVMe hardware queue placement, flash-channel scheduling, or device-internal priorities. It must not be described as proof of SSD head-of-line blocking.

## Analysis of condition-order association

The 16 demand-first versus 14 mixed-first groups have notably different descriptive medians (4.20× versus 6.94× aggregate paired slowdown). The exploratory Mann–Whitney p-value is not below 0.05 (p≈0.140), so this is not conclusive statistical evidence that order changes the effect. Nevertheless, the mixed-condition median demand latency is higher when mixed runs first. A follow-up should explicitly stabilize the drive state, record temperature/power state before and after each condition, use randomized balanced sequences, and include a defined settling interval. Do not pool a follow-up protocol with this dataset without marking the protocol change.
