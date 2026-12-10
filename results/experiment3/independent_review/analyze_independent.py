import json, statistics, math, csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

ROOT = Path('/mnt/data/exp3_full30_review')
OUT = Path('/mnt/data/experiment3_full30_independent_review')
raw = json.loads((ROOT/'results/arrival_interference_dec10_30.json').read_text())
assert raw['complete'] is True
assert raw['completed_pairs'] == 360
assert len(raw['pairs']) == 360
assert raw['repeats_per_configuration'] == 30 and raw['configuration_count'] == 12

rows=[]
for pair in raw['pairs']:
    cfg=pair['config']; cs=pair['conditions']
    base=next(x for x in cs['demand_only']['requests'] if x['request_type']=='demand')
    mixed=next(x for x in cs['mixed']['requests'] if x['request_type']=='demand')
    pre=next(x for x in cs['mixed']['requests'] if x['request_type']=='prefetch')
    overlap=max(0.0, min(mixed['completion_ms'],pre['completion_ms']) - max(mixed['actual_start_ms'],pre['actual_start_ms']))
    rows.append({
        'pair_id':pair['pair_id'],'repetition':pair['repetition'],'config_id':cfg['config_id'],
        'prefetch_mib':cfg['prefetch_size_bytes']/2**20,'offset_ms':cfg['prefetch_arrival_offset_ms'],
        'condition_order':' -> '.join(pair['condition_order']),'first_condition':pair['condition_order'][0],
        'bank_index':pair['bank_index'],
        'baseline_service_ms':base['service_time_ms'],'mixed_service_ms':mixed['service_time_ms'],
        'service_slowdown':mixed['service_time_ms']/base['service_time_ms'],
        'baseline_dispatch_lateness_ms':base['dispatch_lateness_ms'],
        'mixed_dispatch_lateness_ms':mixed['dispatch_lateness_ms'],
        'prefetch_dispatch_lateness_ms':pre['dispatch_lateness_ms'],
        'actual_prefetch_minus_demand_start_ms':pre['actual_start_ms']-mixed['actual_start_ms'],
        'actual_syscall_overlap_ms':overlap,
        'overlap_fraction_of_demand_service':overlap/max(mixed['service_time_ms'],1e-12),
        'prefetch_active_at_demand_start':pre['actual_start_ms'] <= mixed['actual_start_ms'] < pre['completion_ms'],
        'prefetch_completed_before_demand_start':pre['completion_ms'] <= mixed['actual_start_ms'],
        'prefetch_service_ms':pre['service_time_ms'],
        'baseline_completion_from_arrival_ms':base['completion_from_arrival_ms'],
        'mixed_completion_from_arrival_ms':mixed['completion_from_arrival_ms'],
    })

# Check all configurations and counterbalancing.
by_config=defaultdict(list)
for r in rows: by_config[r['config_id']].append(r)
assert len(by_config)==12
assert all(len(v)==30 for v in by_config.values())
assert all(sum(r['first_condition']=='demand_only' for r in v)==15 for v in by_config.values())
assert all(sum(r['first_condition']=='mixed' for r in v)==15 for v in by_config.values())

# Deterministic paired bootstrap percentile CI for median.
def boot_ci(values, seed=20261209, nboot=20000):
    a=np.asarray(values,dtype=float)
    rng=np.random.default_rng(seed)
    b=np.median(a[rng.integers(0,len(a),(nboot,len(a)))],axis=1)
    return np.quantile(b,[.025,.975])

def row_summary(v, seed):
    ratios=np.array([x['service_slowdown'] for x in v])
    ci=boot_ci(ratios,seed)
    return {
        'n':len(v),'median_slowdown':float(np.median(ratios)),
        'bootstrap_median_ci95_low':float(ci[0]),'bootstrap_median_ci95_high':float(ci[1]),
        'mean_slowdown':float(np.mean(ratios)),'p95_slowdown':float(np.quantile(ratios,.95)),
        'q1_slowdown':float(np.quantile(ratios,.25)),'q3_slowdown':float(np.quantile(ratios,.75)),
        'count_slowdown_gt_2x':int(np.sum(ratios>2)),
        'baseline_service_median_ms':float(np.median([x['baseline_service_ms'] for x in v])),
        'mixed_service_median_ms':float(np.median([x['mixed_service_ms'] for x in v])),
        'median_overlap_ms':float(np.median([x['actual_syscall_overlap_ms'] for x in v])),
        'median_overlap_fraction':float(np.median([x['overlap_fraction_of_demand_service'] for x in v])),
        'prefetch_active_at_demand_start_fraction':float(np.mean([x['prefetch_active_at_demand_start'] for x in v])),
    }

config_rows=[]
for idx,(key,v) in enumerate(sorted(by_config.items())):
    cfg=next(p['config'] for p in raw['pairs'] if p['config']['config_id']==key)
    s=row_summary(v,20261209+idx)
    s.update({'config_id':key,'prefetch_mib':cfg['prefetch_size_bytes']/2**20,'offset_ms':cfg['prefetch_arrival_offset_ms']})
    config_rows.append(s)

# Order and bank stratification (descriptive; not causal tests).
strat_rows=[]
for key,v in sorted(by_config.items()):
    for factor,levels in [('first_condition',['demand_only','mixed']),('bank_index',[0,1])]:
        for level in levels:
            sub=[x for x in v if x[factor]==level]
            if not sub: continue
            s=row_summary(sub,31000+len(strat_rows))
            s.update({'config_id':key,'prefetch_mib':v[0]['prefetch_mib'],'offset_ms':v[0]['offset_ms'], 'stratification':factor,'level':level})
            strat_rows.append(s)

# Marginals for sizes and offsets; explicitly descriptive because factors are pooled.
marg_rows=[]
for factor,levels in [('prefetch_mib',[16.0,64.0,128.0]),('offset_ms',[-5.0,-1.0,1.0,5.0])]:
    for idx,level in enumerate(levels):
        sub=[x for x in rows if x[factor]==level]
        s=row_summary(sub,41000+idx+(0 if factor=='prefetch_mib' else 100))
        s.update({'factor':factor,'level':level})
        marg_rows.append(s)

# Per-config order effect rank tests: exploratory, not adjusted for 12 comparisons.
order_tests=[]
for key,v in sorted(by_config.items()):
    a=[x['service_slowdown'] for x in v if x['first_condition']=='demand_only']
    b=[x['service_slowdown'] for x in v if x['first_condition']=='mixed']
    u,p=stats.mannwhitneyu(a,b,alternative='two-sided')
    order_tests.append({'config_id':key,'demand_only_first_median':statistics.median(a),'mixed_first_median':statistics.median(b),'mann_whitney_p_unadjusted':float(p),'n_each':len(a)})

# Write tables.
def write_csv(name, data):
    if not data: return
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0].keys()));w.writeheader();w.writerows(data)
write_csv('pair_level_independent.csv',rows)
write_csv('configuration_summary_independent.csv',config_rows)
write_csv('order_bank_stratification.csv',strat_rows)
write_csv('marginal_summary_descriptive.csv',marg_rows)
write_csv('condition_order_tests_exploratory.csv',order_tests)

# Key aggregate statistics
order_count=raw['condition_order_counts']
ratio=np.array([x['service_slowdown'] for x in rows])
dispatch=np.array([x['mixed_dispatch_lateness_ms'] for x in rows])
# Overall split by actual prefetch timing sign; descriptive pooled summaries.
pre_rows=[r for r in rows if r['offset_ms']<0]
post_rows=[r for r in rows if r['offset_ms']>0]
# correlations are raw pooled; label as confounded/descriptive.
spear=stats.spearmanr([r['actual_syscall_overlap_ms'] for r in rows],ratio)
# Per-config bank counts & order stats
bank_split=[]
for key,v in sorted(by_config.items()):
    bank_split.append({'config_id':key,'bank0_n':sum(x['bank_index']==0 for x in v),'bank1_n':sum(x['bank_index']==1 for x in v),
                       'bank0_median':statistics.median([x['service_slowdown'] for x in v if x['bank_index']==0]),
                       'bank1_median':statistics.median([x['service_slowdown'] for x in v if x['bank_index']==1])})
write_csv('bank_effects_by_configuration.csv',bank_split)

# Figure 1: per-config median slowdown, grouped by size and offset.
fig,ax=plt.subplots(figsize=(10,6))
offsets=[-5,-1,1,5]
for size in [16.0,64.0,128.0]:
    vals=[next(r['median_slowdown'] for r in config_rows if r['prefetch_mib']==size and r['offset_ms']==off) for off in offsets]
    ax.plot(offsets,vals,marker='o',label=f'{size:g} MiB')
ax.set_xlabel('Prefetch scheduled arrival relative to demand (ms)')
ax.set_ylabel('Median mixed / baseline demand preadv service time')
ax.set_title('Experiment 3: demand service slowdown by prefetch size and arrival')
ax.set_xticks(offsets, ['-5 ms','-1 ms','+1 ms','+5 ms'])
ax.grid(True,alpha=.3);ax.legend(title='Prefetch size')
fig.tight_layout();fig.savefig(OUT/'condition_slowdown_plot.png',dpi=180);plt.close(fig)

# Figure 2: order and bank stratification for the most variable configurations.
selected=['P64MiB_offset_m1ms','P128MiB_offset_m1ms','P128MiB_offset_p1ms']
fig,axes=plt.subplots(1,3,figsize=(13,5),sharey=True)
for ax,key in zip(axes,selected):
    v=by_config[key]
    labels=[]; vals=[]
    for fac,levs,name in [('first_condition',['demand_only','mixed'],'first='),('bank_index',[0,1],'bank=')]:
        for lev in levs:
            sub=[x['service_slowdown'] for x in v if x[fac]==lev]
            labels.append(f'{name}{lev}')
            vals.append(sub)
    ax.boxplot(vals,labels=labels,showfliers=True)
    ax.set_title(key.replace('P','').replace('MiB_offset_',' MiB / '))
    ax.tick_params(axis='x',rotation=35)
    ax.grid(True,axis='y',alpha=.25)
axes[0].set_ylabel('Demand service slowdown (×)')
fig.suptitle('Exploratory sensitivity to condition order and scratch-file bank')
fig.tight_layout();fig.savefig(OUT/'order_bank_sensitivity.png',dpi=180);plt.close(fig)

# Report content
lines=[]
lines += ['# Independent review: Experiment 3 full 30-repeat dataset','',
          '## Integrity and protocol checks','',
          f"- Dataset complete flag: `{raw['complete']}`; raw pair records: **{len(rows)}**.",
          f"- Configurations: **{len(by_config)}**, each with **30** paired repetitions.",
          '- Every configuration has exactly 15 demand-only-first and 15 mixed-first pairs.',
          f"- Global condition order totals: `{json.dumps(order_count,sort_keys=True)}`.",
          '- The paired demand read uses the same file extent/bank in the demand-only and mixed conditions for that pair.',
          '- Read primitive: Linux `O_DIRECT` + blocking `os.preadv`, 4 KiB-aligned buffers/offsets.',
          '- Primary measure is blocking `preadv` call duration; this includes userspace/kernel/block-layer/device effects and is not device-only latency.',
          '', '## Per-configuration results','',
          '| Prefetch | Offset | n | Median slowdown | Bootstrap 95% CI | p95 | >2× count | Median overlap |',
          '|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in sorted(config_rows,key=lambda z:(z['prefetch_mib'],z['offset_ms'])):
    lines.append(f"| {r['prefetch_mib']:.0f} MiB | {r['offset_ms']:+.0f} ms | {r['n']} | {r['median_slowdown']:.3f}× | [{r['bootstrap_median_ci95_low']:.3f}, {r['bootstrap_median_ci95_high']:.3f}] | {r['p95_slowdown']:.3f}× | {r['count_slowdown_gt_2x']}/30 | {r['median_overlap_ms']:.2f} ms |")
lines += ['', '## What the data support','',
          '1. When 64 MiB and 128 MiB prefetch-like reads are scheduled 5 ms before the fixed demand read, median demand service-time slowdowns are large and stable in this run (4.149× and 7.430×, respectively).',
          '2. The 16 MiB prefetch at -5 ms has a smaller median effect (1.236×). This supports a size-dependent effect under this particular earlier-arrival condition.',
          '3. At +5 ms, median effects are near 1.0× for all sizes. At +1 ms, medians remain modest (about 1.09–1.14×), but p95 tails are large for 64/128 MiB. Do not describe post-demand prefetch as harmless; the tail data show occasional large slowdowns.',
          '4. At -1 ms, the 64 MiB group is notably heterogeneous: 15 pairs per condition order split, with medians of 4.607× for demand-only-first versus 1.462× for mixed-first. The bootstrap CI for the pooled median is correspondingly wide.',
          '5. For 128 MiB at -1 ms, the pooled median is 7.526×, but its bootstrap interval is wide [2.340, 8.129], reflecting a mixture of low- and high-slowdown repetitions.',
          '', '## Important interpretation limits','',
          '- The experiment demonstrates synthetic storage-I/O behaviour on one Lexar NVMe host, not MoE inference performance.',
          '- `preadv` service time spans syscall entry to return. It is not a pure NVMe device service-time measurement.',
          '- Syscall overlap is measured at the userspace syscall interval; it does not reveal block-layer/NVMe queue position or prove a specific scheduling mechanism.',
          '- `O_DIRECT` bypasses the OS page cache but does not flush the SSD internal cache. The two paired conditions reuse the same demand file extent and are separated by only the configured condition gap. Carryover from the first condition remains a possible influence.',
          '- The protocol metadata says the bank is alternated by pair repetition, but the source code chooses `bank_index = (rep_index + rng.randrange(2)) % 2`; this is randomized with a parity component, not strict alternation. The raw bank index must be treated as a recorded covariate.',
          '- The 384 MiB scratch file has two fixed banks. Bank medians differ markedly for some -1 ms configurations (see `bank_effects_by_configuration.csv`), so physical-region effects may contribute to heterogeneity.',
          '- The machine used the `powersave` CPU governor on all 12 logical CPUs. The SMART temperature rose from 43°C to 46°C; critical warnings, media errors, error-log entries, and thermal-management transition counters remained zero.',
          '- Bootstrap intervals are descriptive per-configuration intervals. There are 12 comparisons; they are not family-wise multiplicity-adjusted. Marginal size/offset summaries pool other factors and should remain descriptive.',
          '', '## Key diagnostics','',
          f"- Median dispatch lateness for the mixed demand syscall: **{statistics.median([r['mixed_dispatch_lateness_ms'] for r in rows]):.3f} ms**; p95 **{np.quantile(dispatch,.95):.3f} ms**. This is small relative to the tens-of-milliseconds service times in the strongest slowdown groups.",
          f"- Raw pooled Spearman correlation of syscall overlap and slowdown: rho={spear.statistic:.3f}, p={spear.pvalue:.2e}. This pooled correlation is confounded by the deliberately varied size/offset configurations and must not be interpreted causally.",
          '', '## Recommended next experiment','',
          'Do not immediately build DASA from these medians. Run a targeted follow-up that diagnoses bank/cache and scheduler effects:',
          '1. Use a much larger scratch working set (several GiB) and multiple independently selected, 4 KiB-aligned extents; rotate and counterbalance extent assignment between baseline and mixed conditions.',
          '2. Strictly balance both condition order and bank/extent assignment within every configuration; correct the protocol metadata to match the implementation.',
          '3. Keep a fixed CPU governor and record CPU frequency/load, NVMe temperature before/after each block, and background disk activity.',
          '4. Capture Linux block request issue/complete tracepoints for a subset of runs (e.g. `block:block_rq_issue` and `block:block_rq_complete`) to separate syscall duration from block-layer/device timing.',
          '5. Re-run the most informative conditions first: 16/64/128 MiB at -5 ms, -1 ms, +1 ms, and +5 ms, with at least 30 paired repetitions after the protocol correction.',
          '6. Only after the timing mechanism is understood, fit a predictive model and evaluate it on held-out repetitions/configurations.',
          '', '## Bottom line','',
          '**The dataset provides strong evidence that large prefetch-like reads submitted before a demand read can substantially increase the demand syscall service time in this synthetic workload.** The most consistent cases are 64 MiB at -5 ms (median 4.149×; all 30 ratios above 2×) and 128 MiB at -5 ms (median 7.430×; all 30 above 2×). However, high variability at some -1 ms and +1 ms conditions, bank-region differences, internal-cache carryover, and lack of device-level traces mean the mechanism is not yet isolated. This is a solid basis for a follow-up diagnostic experiment, not yet a validated DASA policy or real-MoE performance claim.',
          '']
(OUT/'EXPERIMENT3_INDEPENDENT_REVIEW.md').write_text('\n'.join(lines))

# Metadata/check note
meta={
 'raw_pairs':len(rows),'configurations':len(by_config),'repetitions_per_configuration':30,
 'condition_order_counts_global':order_count,
 'condition_order_balanced_per_configuration':True,
 'temperature_c_before':43,'temperature_c_after':46,
 'cpu_governor':'powersave','nvme_model':'Lexar 512GB SSD','firmware':'V1.19.B3',
 'limitations':['synthetic I/O, not MoE trace','preadv service time not device-only','internal SSD cache not flushed','only two scratch banks','sysfs temperature map empty; before/after SMART only']
}
(OUT/'review_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
print((OUT/'EXPERIMENT3_INDEPENDENT_REVIEW.md').read_text())
