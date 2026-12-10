import json, math, statistics, random, csv, os
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
RESULTS=ROOT/'results'
newp=RESULTS/'contention_measured.json'
oldp=RESULTS/'archive'/'contention_archived_7repeat_legacy_timing.json'
out=RESULTS/'analysis'; out.mkdir(parents=True, exist_ok=True)
new=json.loads(newp.read_text()); old=json.loads(oldp.read_text())
RNG=np.random.default_rng(20261209)
B=20000

def boot_ci(x, func=np.mean):
    a=np.asarray(x, dtype=float)
    ix=RNG.integers(0,len(a), size=(B,len(a)))
    vals=func(a[ix], axis=1)
    return np.quantile(vals,[.025,.975])

def stat(x):
    a=np.asarray(x,float); lo,hi=boot_ci(a, np.mean)
    mlo,mhi=boot_ci(a,np.median)
    return {'n':len(a),'mean':a.mean(),'median':np.median(a),'sd':a.std(ddof=1),'cv_pct':(a.std(ddof=1)/a.mean()*100 if a.mean() else 0),'mean_ci_low':lo,'mean_ci_high':hi,'median_ci_low':mlo,'median_ci_high':mhi,'min':a.min(),'max':a.max()}

payload_rows=[]
for nr,orow in zip(new['payload_curve'],old['payload_curve']):
    nbytes=nr['bytes']; solo=nr['solo_samples_ms']; pair=nr['pair_samples_ms']
    ss=stat(solo); ps=stat(pair)
    solo_med=float(np.median(solo)); pair_med=float(np.median(pair)); inflation=pair_med/solo_med
    solo_gbps=nbytes/(solo_med/1000)/1e9
    pair_stream=nbytes/(pair_med/1000)/1e9
    pair_agg=2*pair_stream
    # Bootstrap independent samples for ratio of medians and aggregate throughput advantage relative to solo.
    si=RNG.integers(0,len(solo),size=(B,len(solo))); pi=RNG.integers(0,len(pair),size=(B,len(pair)))
    ratios=np.median(np.asarray(pair)[pi],axis=1)/np.median(np.asarray(solo)[si],axis=1)
    infl_ci=np.quantile(ratios,[.025,.975])
    row={
       'bytes':nbytes,'size_mib':nbytes/(1<<20),
       'solo_median_ms':solo_med,'solo_mean_ms':ss['mean'],'solo_sd_ms':ss['sd'],'solo_mean_ci95_low_ms':ss['mean_ci_low'],'solo_mean_ci95_high_ms':ss['mean_ci_high'],
       'pair_group_completion_median_ms':pair_med,'pair_mean_ms':ps['mean'],'pair_sd_ms':ps['sd'],'pair_mean_ci95_low_ms':ps['mean_ci_low'],'pair_mean_ci95_high_ms':ps['mean_ci_high'],
       'inflation_median_ratio':inflation,'inflation_boot_ci95_low':infl_ci[0],'inflation_boot_ci95_high':infl_ci[1],
       'solo_gbps_from_median':solo_gbps,'group_window_equivalent_gbps':pair_stream,'pair_aggregate_gbps':pair_agg,
       'aggregate_pair_vs_solo_pct':(pair_agg/solo_gbps-1)*100,
       'baseline_solo_median_ms':orow['solo_ms'],'baseline_pair_median_ms':orow['pair_ms'],'baseline_inflation':orow['inflation'],
       'solo_median_change_pct_vs_baseline':(solo_med/orow['solo_ms']-1)*100,
       'pair_median_change_pct_vs_baseline':(pair_med/orow['pair_ms']-1)*100,
    }
    payload_rows.append(row)

qd_rows=[]
for r in new['queue_depth_matrix']:
    samples=np.asarray(r['samples_ms'],float)
    qd=r['qd']; nbytes=r['chunk_bytes']; size_mib=nbytes/(1<<20)
    s=stat(samples)
    through=qd*nbytes/(samples/1000)/1e9
    ts=stat(through)
    qd_rows.append({
      'chunk_bytes':nbytes,'chunk_mib':size_mib,'app_concurrent_readers':qd,
      'group_completion_median_ms':np.median(samples),'group_completion_mean_ms':s['mean'],'group_completion_sd_ms':s['sd'],
      'group_completion_mean_ci95_low_ms':s['mean_ci_low'],'group_completion_mean_ci95_high_ms':s['mean_ci_high'],
      'aggregate_gbps_median':np.median(through),'aggregate_gbps_mean':ts['mean'],'aggregate_gbps_sd':ts['sd'],
      'aggregate_gbps_mean_ci95_low':ts['mean_ci_low'],'aggregate_gbps_mean_ci95_high':ts['mean_ci_high'],
    })

# Write CSVs
for name, rows in [('payload_stats.csv',payload_rows),('queue_depth_stats.csv',qd_rows)]:
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# Compact key numbers
anchor=payload_rows[-1]
qd_by={(r['chunk_mib'],r['app_concurrent_readers']):r for r in qd_rows}
# Bootstrap difference between pair aggregate and solo? Report as derived from median summary only.

# Create plots (matplotlib; no explicit colors/styles)
import matplotlib.pyplot as plt

# 1: inflation over payload
fig,ax=plt.subplots(figsize=(8,5))
xs=[r['size_mib'] for r in payload_rows]; ys=[r['inflation_median_ratio'] for r in payload_rows]
lo=[r['inflation_boot_ci95_low'] for r in payload_rows]; hi=[r['inflation_boot_ci95_high'] for r in payload_rows]
ax.errorbar(xs,ys,yerr=[np.array(ys)-np.array(lo),np.array(hi)-np.array(ys)],marker='o',capsize=3)
ax.axhline(2.0,linestyle='--',linewidth=1)
ax.set_xscale('log',base=2); ax.set_xlabel('Read payload per stream (MiB)'); ax.set_ylabel('Pair group completion / solo completion')
ax.set_title('Two-reader completion-time inflation by payload')
ax.grid(True,which='both',alpha=.25); fig.tight_layout(); fig.savefig(out/'payload_inflation.png',dpi=180); plt.close(fig)

# 2: aggregate throughput vs qd, grouped by size
fig,ax=plt.subplots(figsize=(8,5))
for size in sorted(set(r['chunk_mib'] for r in qd_rows)):
    rr=sorted([r for r in qd_rows if r['chunk_mib']==size],key=lambda z:z['app_concurrent_readers'])
    ax.plot([r['app_concurrent_readers'] for r in rr],[r['aggregate_gbps_median'] for r in rr],marker='o',label=f'{size:g} MiB')
ax.set_xlabel('Concurrent application reader threads (labelled QD in source data)'); ax.set_ylabel('Aggregate group throughput (GB/s)')
ax.set_title('Aggregate read throughput vs concurrent readers')
ax.legend(ncol=2); ax.grid(True,alpha=.25); fig.tight_layout(); fig.savefig(out/'qd_throughput.png',dpi=180); plt.close(fig)

# 3 baseline vs new anchor latency, annotate protocol change
fig,ax=plt.subplots(figsize=(7,4.5))
labels=['Solo 189 MiB','Two concurrent 189 MiB reads']
oldvals=[old['anchor']['solo_ms'],old['anchor']['pair_ms']]
newvals=[new['anchor']['solo_ms'],new['anchor']['pair_ms']]
pos=np.arange(2); width=.35
ax.bar(pos-width/2,oldvals,width,label='Archived baseline (7 repeats)')
ax.bar(pos+width/2,newvals,width,label='Fresh remeasurement (30 repeats)')
ax.set_xticks(pos,labels); ax.set_ylabel('Completion time (ms)'); ax.set_title('189 MiB anchor: archived vs fresh protocol')
ax.legend(); ax.grid(axis='y',alpha=.25); fig.tight_layout(); fig.savefig(out/'anchor_comparison.png',dpi=180); plt.close(fig)

# Report content
lines=[]
lines += ['# December 9, 2026 NVMe contention remeasurement: analysis','',
'## Executive result','',
'The fresh 30-repeat run reproduces the large-payload two-reader completion-time pattern on the recorded Lexar 512 GB NVMe: for the 198,180,864-byte anchor, median solo completion is %.4f ms and median two-reader group completion is %.4f ms, a %.4f× ratio. The median-derived solo throughput is %.3f GB/s; the paired run corresponds to %.3f GB/s aggregate (%.3f GB/s as a group-window-equivalent accounting rate).' % (anchor['solo_median_ms'],anchor['pair_group_completion_median_ms'],anchor['inflation_median_ratio'],anchor['solo_gbps_from_median'],anchor['pair_aggregate_gbps'],anchor['group_window_equivalent_gbps']),
'',
'This supports a narrow conclusion: two simultaneous large direct reads share a saturated throughput resource on this host under this test protocol. It does **not** demonstrate that prefetching degrades actual MoE inference, and it does not identify per-request completion times within the concurrent group.','',
'## 1. Measurement provenance','',
'- Measurement label: fresh synchronized remeasurement; not the archived baseline.',
'- Repetitions: 30 per payload/worker-count point.',
'- I/O: Linux `O_DIRECT` + `preadv`, 4 KiB-aligned buffers and offsets.',
'- Two-read timing: barrier-synchronized workers; timer runs from release until all reads complete.',
'- Cache handling: `POSIX_FADV_DONTNEED` advises the OS page cache to drop pages; it does not flush the SSD controller cache.',
'- Scratch file: 640 MiB; filesystem: ext4 mounted on `/dev/nvme0n1p2`.',
'- Device: Lexar 512GB SSD, firmware V1.19.B3; kernel 7.0.0-48-generic; Python 3.14.4.',
'- Recorded host memory: 7.0 GiB RAM, 4 GiB swap; 2.5 GiB available at capture time.',
'',
'## 2. Two-reader payload curve','',
'| Payload | Solo median | Pair group completion median | Inflation | Pair aggregate throughput | Group-window-equivalent accounting rate |',
'|---:|---:|---:|---:|---:|---:|']
for r in payload_rows:
 size_label = '256 KiB (0.25 MiB)' if abs(r['size_mib'] - 0.25) < 1e-9 else f"{r['size_mib']:g} MiB"
 lines.append('| %s | %.4f ms | %.4f ms | %.3f× | %.3f GB/s | %.3f GB/s |' % (size_label,r['solo_median_ms'],r['pair_group_completion_median_ms'],r['inflation_median_ratio'],r['pair_aggregate_gbps'],r['group_window_equivalent_gbps']))
lines += ['', '![Two-reader payload inflation](payload_inflation.png)','',
'Interpretation:',
'- At 256 KiB and 1 MiB, concurrency increases aggregate throughput relative to the solo median, but the group completion time is still longer than a solo read.',
'- At 4 MiB and above, the pair aggregate rate is close to the solo rate; by 64–189 MiB it is approximately at the same ~3.4 GB/s plateau.',
'- At the 189 MiB anchor, the paired group takes almost exactly twice the solo time while aggregate bandwidth remains almost unchanged. This is consistent with two equal-size reads sharing a saturated device-level resource.',
'- The reported group-window-equivalent accounting rate is `payload_bytes / pair_group_completion_time`; it is not an individually timestamped stream rate.','',
'## 3. Concurrent-reader matrix (source field `qd`)','',
'The benchmark implementation uses one Python thread per read, releases them through a barrier, and measures until all have completed. Therefore these values should be described as **concurrent application reader threads**, not as a directly measured NVMe hardware submission-queue depth.','',
'| Chunk | Readers | Group completion median | Aggregate throughput median |',
'|---:|---:|---:|---:|']
for r in qd_rows:
 size_label = '256 KiB' if abs(r['chunk_mib'] - 0.25) < 1e-9 else f"{r['chunk_mib']:g} MiB"
 lines.append('| %s | %d | %.4f ms | %.3f GB/s |' % (size_label,r['app_concurrent_readers'],r['group_completion_median_ms'],r['aggregate_gbps_median']))
lines += ['', '![Throughput by concurrent readers](qd_throughput.png)','',
'Observed pattern:',
'- At 256 KiB–4 MiB, increasing concurrent readers improves aggregate throughput, indicating that the SSD/host path is not fully utilized by one small read at a time.',
'- At 16 MiB, aggregate throughput is already near 3.25 GB/s at one reader and rises only slightly to ~3.37 GB/s at eight readers.',
'- At 64 MiB, throughput is about 3.40 GB/s at one reader and does not improve with additional readers; group completion time scales with the number of reads.',
'- This is evidence of a workload-size-dependent throughput plateau on this device, not a universal queue-depth law.','',
'## 4. Archived baseline comparison','',
'The previous archived dataset used 7 repeats and included worker-thread creation in the timed concurrent interval. The new protocol starts timing after all workers have reached a synchronization barrier and just before release; it uses 30 repeats. The source README explicitly treats these as separate protocols.','',
'| Anchor metric (189 MiB) | Archived baseline | Fresh remeasurement | Change |',
'|---|---:|---:|---:|',
'| Solo median | %.4f ms | %.4f ms | %.3f%% |' % (old['anchor']['solo_ms'],new['anchor']['solo_ms'],anchor['solo_median_change_pct_vs_baseline']),
'| Pair group median | %.4f ms | %.4f ms | %.3f%% |' % (old['anchor']['pair_ms'],new['anchor']['pair_ms'],anchor['pair_median_change_pct_vs_baseline']),
'| Inflation | %.3f× | %.3f× | — |' % (old['anchor']['inflation'],anchor['inflation_median_ratio']),
'',
'At the anchor, the median values are numerically very close (less than about 0.13% difference), which is encouraging. Because the protocols and repeat counts differ, this is a consistency check, not a controlled same-protocol reproducibility study. The smaller payload rows show larger differences and should not be pooled with the archived medians.','',
'![Anchor comparison](anchor_comparison.png)','',
'## 5. Statistical notes','',
'All payload solo/pair sample arrays contain 30 observations each; each of the 24 concurrent-reader cells also contains 30 group-completion observations. The CSV files report sample means, medians, standard deviations, coefficient of variation, and percentile-bootstrap 95% confidence intervals for means. The inflation confidence intervals bootstrap the ratio of independently resampled solo and pair medians. Because solo and pair runs are not paired by a shared trial condition, the ratio interval is not a paired analysis.','',
'The published rounded medians in the JSON are the primary descriptive values. Confidence intervals quantify variation across the 30 observed runs under this exact host/protocol; they do not account for day-to-day, device-to-device, OS-version, thermal, or workload variation.','',
'## 6. Important limitations before using this in a paper','',
'1. **No individual completion timestamps.** The two-reader and multi-reader measurements stop when the last read finishes. They do not reveal the completion time of each demand-like or prefetch-like request, nor which request was delayed more.',
'2. **No mixed demand/prefetch experiment yet.** All reads in each concurrent group are equal-sized, issued to distinct offsets, and released together. Real MoE traffic is heterogeneous and staggered.',
'3. **Not a hardware-QD measurement.** The code uses blocking `preadv` calls from Python threads; `qd` denotes the number of concurrent reader threads, not a directly observed NVMe command queue depth.',
'4. **Cache state is only partially controlled.** `POSIX_FADV_DONTNEED` is advisory and `O_DIRECT` bypasses the OS page cache, but the benchmark does not flush the SSD internal cache or control its SLC/DRAM cache state.',
'5. **Single machine and single SSD.** No other SSD, host, PCIe link, kernel, or filesystem has been tested.',
'6. **Host pressure.** The environment record shows only 2.5 GiB available RAM and 2.1 GiB swap used at capture time. No CPU governor, NVMe temperature, SMART health, PCIe negotiated link, or concurrent background I/O record is included.',
'7. **Fixed read ordering.** Within each payload repetition, solo is measured before pair. A randomized or counterbalanced order would better control temporal drift.',
'8. **No inference validation.** These results say nothing directly about tokens/s, time-to-first-token, inter-token latency, GPU idle time, or model output correctness.','',
'## 7. What can be claimed now','',
'**Defensible statement:** On one Lexar 512 GB NVMe under a Linux `O_DIRECT` benchmark, two barrier-released equal-size large reads completed in approximately twice the solo-read time, while group aggregate throughput remained near the solo throughput plateau (~3.4 GB/s). For small requests, concurrency improved aggregate throughput, with the benefit diminishing as request size increased.','',
'**Not yet defensible:** “Prefetching hurts MoE inference,” “the proposed controller improves inference,” “this is a universal NVMe contention law,” or “the benchmark measured actual hardware queue depth.”','',
'## 8. Next experiment: mixed demand/prefetch schedule','',
'Implement a trace-driven mixed-size benchmark with one demand read and one or more speculative reads. Give every read an ID, type, size, arrival timestamp, offset, start timestamp, and completion timestamp. Use staggered arrivals as well as simultaneous arrivals. Compare at least:',
'- demand-only baseline;',
'- always-prefetch;',
'- demand-priority queueing;',
'- bounded-concurrency prefetch;',
'- deadline-aware admission.',
'',
'Primary metrics: demand p50/p95/p99 latency, demand slowdown against the matched demand-only run, useful-prefetch ratio (prefetched bytes consumed before eviction), wasted bytes, aggregate throughput, and total request completion time. Randomize/counterbalance trial order, record NVMe temperature and link information, and repeat on a second storage device before generalizing.','',
'## Files','',
'- `payload_stats.csv`: raw-sample descriptive and bootstrap statistics by payload.',
'- `queue_depth_stats.csv`: concurrent-reader group completion and throughput statistics.',
'- `payload_inflation.png`, `qd_throughput.png`, `anchor_comparison.png`: plots.',
'- `contention_recheck_dec09.json`: original uploaded measurement payload, unchanged.',
'- `environment_dec09.txt`: original uploaded environment record, unchanged.',
'- `analyze_dec09.py`: analysis code.','']
(out/'ANALYSIS_REPORT.md').write_text('\n'.join(lines))
# Copy exact raw files into report dir
import shutil
shutil.copy2(newp,out/'contention_recheck_dec09.json'); shutil.copy2(RESULTS/'environment_dec09.txt',out/'environment_dec09.txt')
# Save code itself
shutil.copy2(Path(__file__),out/'analyze_dec09.py')

# Also emit concise console results
print('ANCHOR',anchor)
print('\nPAYLOAD SUMMARY')
for r in payload_rows:
 print(f"{r['size_mib']:7g} MiB: solo {r['solo_median_ms']:.4f} ms, pair-group {r['pair_group_completion_median_ms']:.4f} ms, infl {r['inflation_median_ratio']:.3f} [{r['inflation_boot_ci95_low']:.3f},{r['inflation_boot_ci95_high']:.3f}], solo {r['solo_gbps_from_median']:.3f} GB/s, pair aggregate {r['pair_aggregate_gbps']:.3f} GB/s, agg delta {r['aggregate_pair_vs_solo_pct']:+.1f}%")
print('\nQD')
for size in sorted(set(r['chunk_mib'] for r in qd_rows)):
 rr=sorted([r for r in qd_rows if r['chunk_mib']==size],key=lambda z:z['app_concurrent_readers'])
 vals=', '.join(f"{r['app_concurrent_readers']}:{r['aggregate_gbps_median']:.3f}" for r in rr)
 print(size, vals)
print('\nOUTPUT',out)
