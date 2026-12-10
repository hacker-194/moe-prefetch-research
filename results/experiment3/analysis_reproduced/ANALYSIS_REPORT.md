# Experiment 3: Arrival-time interference analysis

- Complete paired comparisons: 360
- Repetitions per configuration: 30
- Number of size/offset configurations: 12
- Condition order totals: `{"demand_only_first": 180, "mixed_first": 180}`

## Per-configuration results

| Prefetch size | Prefetch arrival vs demand | n | Median service slowdown | Bootstrap 95% CI | Median syscall overlap | Prefetch active at demand start |
|---:|---:|---:|---:|---:|---:|---:|
| 128 MiB | -1 ms | 30 | 7.526x | [2.340, 8.129] | 50.335 ms | 100% |
| 128 MiB | -5 ms | 30 | 7.430x | [6.808, 7.615] | 45.741 ms | 100% |
| 128 MiB | +1 ms | 30 | 1.140x | [1.084, 1.339] | 6.760 ms | 0% |
| 128 MiB | +5 ms | 30 | 1.002x | [0.997, 1.005] | 1.960 ms | 0% |
| 16 MiB | -1 ms | 30 | 1.862x | [1.541, 1.889] | 7.634 ms | 100% |
| 16 MiB | -5 ms | 30 | 1.236x | [1.226, 1.268] | 1.776 ms | 100% |
| 16 MiB | +1 ms | 30 | 1.091x | [1.039, 1.236] | 6.620 ms | 0% |
| 16 MiB | +5 ms | 30 | 1.005x | [0.999, 1.013] | 1.994 ms | 0% |
| 64 MiB | -1 ms | 30 | 1.468x | [1.459, 4.594] | 10.301 ms | 100% |
| 64 MiB | -5 ms | 30 | 4.149x | [4.031, 4.170] | 21.718 ms | 100% |
| 64 MiB | +1 ms | 30 | 1.135x | [1.065, 1.229] | 6.751 ms | 0% |
| 64 MiB | +5 ms | 30 | 1.002x | [0.999, 1.006] | 1.957 ms | 0% |

## Interpretation limits

- The workload is synthetic and is not a trace captured from a real MoE runtime.
- The primary outcome is blocking preadv service-time ratio (mixed demand / paired demand-only control).
- preadv service time includes userspace syscall, kernel/block-layer, and device effects; it is not device-only latency.
- Dispatch lateness is actual syscall start minus scheduled arrival and is not NVMe hardware queue wait.
- Measured syscall-interval overlap does not establish where requests sat in the Linux block layer or NVMe controller.
- O_DIRECT bypasses ordinary page cache, but the SSD internal cache is not flushed.
- Confidence intervals bootstrap paired repetitions within each displayed group; marginal size/offset groups pool other factor levels descriptively.
- No causal claim about a specific scheduler or end-to-end MoE inference is supported by this experiment alone.
