# Phase 1 — io_uring NVMe demand-vs-prefetch benchmark

Generated from `requests_20261210_084215.csv` (10400 request records) and `20261210_084215_phase1_20261210_084215.json`.

## Environment (captured before the run)

| Field | Value |
|---|---|
| CPU | 11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz |
| CPU governor | powersave |
| RAM | 7.0 GiB total, 3.6 GiB available at probe |
| Swap in use | 2.5 GiB |
| GPU | NVIDIA GeForce GTX 1650, 4096 MiB, 4 MiB, 595.112.07, P8, 42, 300 MHz, 405 MHz |
| NVMe | Lexar 512GB SSD fw V1.19.B3 |
| PCIe | 8.0 GT/s PCIe, width 4 (max 8.0 GT/s PCIe x4) |
| Kernel | 7.0.0-48-generic |
| Filesystem | ext4 /dev/nvme0n1p2 / rw,relatime |
| SMART | unavailable: /dev/nvme0: Permission denied |

## Solo demand reads (O_DIRECT, random 4 KiB-aligned offsets)

| Payload | n | p50 ms | p95 ms | p99 ms | p50 GB/s |
|---:|---:|---:|---:|---:|---:|
| 0.25 MiB | 200 | 0.445 | 0.529 | 0.553 | 0.59 |
| 1.00 MiB | 200 | 0.804 | 0.905 | 0.952 | 1.30 |
| 4.00 MiB | 200 | 1.956 | 2.135 | 2.325 | 2.14 |
| 16.00 MiB | 200 | 6.823 | 7.085 | 8.417 | 2.46 |

## Demand latency vs in-flight prefetch (16 MiB prefetches, +200 us stagger)

| QD | n | demand p50 | p95 | p99 | inflation p50 | p95 | p99 | prefetch in flight |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 150 | 4.87 | 7.10 | 7.86 | 2.49x | 3.32x | 3.38x | 100% |
| 2 | 150 | 11.23 | 12.64 | 13.30 | 5.74x | 5.92x | 5.72x | 100% |
| 3 | 150 | 16.11 | 17.53 | 20.07 | 8.24x | 8.21x | 8.63x | 100% |
| 4 | 150 | 19.68 | 22.40 | 24.89 | 10.06x | 10.49x | 10.71x | 100% |
| 5 | 150 | 26.16 | 29.42 | 30.76 | 13.37x | 13.78x | 13.23x | 100% |
| 6 | 150 | 21.64 | 33.58 | 35.60 | 11.06x | 15.72x | 15.32x | 100% |
| 7 | 150 | 35.19 | 38.85 | 40.41 | 17.99x | 18.19x | 17.38x | 100% |
| 8 | 150 | 24.22 | 42.80 | 46.27 | 12.38x | 20.04x | 19.90x | 100% |

## Demand size sweep at QD=4 (16 MiB prefetches)

| Demand size | n | p50 ms | p95 ms | p99 ms | inflation p50 |
|---:|---:|---:|---:|---:|---:|
| 0.25 MiB | 150 | 13.96 | 21.84 | 23.97 | 31.35x |
| 1.00 MiB | 150 | 20.42 | 24.44 | 25.29 | 25.41x |
| 4.00 MiB | 150 | 14.16 | 23.89 | 26.31 | 7.24x |
| 16.00 MiB | 150 | 24.74 | 26.94 | 29.18 | 3.63x |

## Measurement semantics and threats to validity

- Latency is `submit invocation -> CQE observed` in userspace (`CLOCK_MONOTONIC`). It includes syscall, io-wq dispatch, kernel/block layer and device; it is **not** device-only service time.
- No block-layer trace was captured, so queue placement is not observable.
- Scratch file blocks were pre-written (`dd oflag=direct`); a `fallocate`-only file returns unwritten extents from memory and fakes bandwidth. This was detected and fixed during a smoke run.
- `IOSQE_ASYNC` is set so the ring does not execute the read inline inside `io_uring_submit`; without it the batch submit blocked for the whole I/O and prefetches were already done before the demand was issued.
- CPU governor was `powersave` (not fixed); the host had 2.5 GiB swap in use and 3.6 GiB available RAM during the probe. Other host activity is uncontrolled.
- One device, one host, one session; percentiles are within-run and not family-wise adjusted.
- Binary sha256 `96f4d2c986218b4e...`, source sha256 `e0f0d7887aafb814...`.

