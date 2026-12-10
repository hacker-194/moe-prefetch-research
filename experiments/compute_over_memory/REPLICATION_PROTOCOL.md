# Replication protocol for a second host or SSD

The bundled measurements come from one Lexar 512 GB NVMe SSD in one laptop. This
environment exposes a single physical device (`nvme0n1`), so no replication was
run and none of the paper's numbers were confirmed twice. The protocol below is
what a second run must do; it uses only scripts that exist in this artifact.

## Steps

1. Capture the environment before measuring:
   `python3 experiments/hardware_probe.py <label>` — host, kernel, CPU governor,
   PCIe link, firmware, SMART when root is available.
2. Build the harness as in the paper's reproducibility section, then run
   `python3 run_phase1.py` from `experiments/compute_over_memory/`. It writes a
   timestamped `phase1/run_*.json` plus a per-request CSV; nothing is overwritten.
3. Repeat the equal-size pair protocol:
   `python scripts/measure_contention.py --repeats 30 --output results/recheck_<id>.json`.
4. Keep the new `run_*.json` and CSV in their own directory. Do not append them to
   the bundled log: the paper's rule is that runs from different devices, hosts, or
   protocols are never pooled.
5. Compare by reading the two JSON files side by side; no script in this artifact
   pools them automatically.

## Acceptance criteria, fixed before running

| Claim | Bundled value | Replication passes if |
|---|---|---|
| One in-flight 16 MiB prefetch inflates the 4 MiB demand median | 2.49× | same sign, 1.5×–4× |
| Four in-flight prefetches inflate it | 10.06× | same sign, ≥5× |
| Smallest demand is hurt most in relative terms at q=4 | 31.35× at 256 KiB vs 3.63× at 16 MiB | ordering preserved |
| p95 rises with q while the median does not | see the depth table | p95 monotone, median not |
| Pair makespan understates demand latency | 6.2× | ≥3× |

Absolute medians are expected to differ by tens of percent between hosts; the
paper already reports a 39% spread for the same cell here. Only ordering, sign,
and the divergence between median and p95 are treated as reproducible.
