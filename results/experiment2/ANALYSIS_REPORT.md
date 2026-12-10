# Mixed demand–prefetch contention analysis

Paired repetitions: 30
Median paired mean-demand slowdown: 4.6206x
95% paired bootstrap CI: [4.1592, 6.9393]

## Per-request results

| Request | Baseline median (ms) | Mixed median (ms) | Median slowdown | Bootstrap 95% CI |
|---|---:|---:|---:|---:|
| D1 | 6.677 | 6.736 | 1.010x | [0.961, 1.060] |
| D2 | 3.172 | 35.575 | 11.205x | [10.594, 12.548] |
| D3 | 6.983 | 31.196 | 4.465x | [3.851, 7.873] |

## Interpretation limits

- A slowdown above 1.0 means demand completion-from-arrival latency was higher in the mixed condition.
- Completion-from-arrival includes user-space dispatch lateness plus read service time.
- Service time is preadv invocation-to-return and includes software, kernel, block-layer and device effects.
- No NVMe hardware queue-wait timestamps or individual block-request traces are collected.
- This is a synthetic mixed-I/O experiment, not actual MoE inference and not a test of a scheduling controller.
- The confidence intervals quantify paired-run variability for this workload/device/protocol; they do not establish cross-device generality.
