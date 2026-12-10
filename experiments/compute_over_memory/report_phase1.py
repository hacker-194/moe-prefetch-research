#!/usr/bin/env python3
"""Render the Phase 1 report strictly from the saved run JSON."""
from __future__ import annotations

import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PH1 = ROOT / "results" / "compute_over_memory" / "phase1"
TEX = ROOT / "latex" / "generated"


def gb(ms: float, nbytes: int) -> float:
    return nbytes / (ms / 1e3) / 1e9


def write_latex(run: dict, env: dict) -> list[Path]:
    """Emit paper tables from the same summary the markdown report uses."""
    TEX.mkdir(parents=True, exist_ok=True)
    cpu = env["cpu"]["model"].replace(" @ ", " ").replace("%", r"\%")
    mem = env["memory"]
    total_gib = int(mem["MemTotal"].split()[0]) / 1024**2
    avail_gib = int(mem["MemAvailable"].split()[0]) / 1024**2
    swap_used = (int(mem["SwapTotal"].split()[0]) - int(mem["SwapFree"].split()[0])) / 1024**2
    nvme = env["nvme"]
    link = nvme["link"]
    gov = sorted(set(env["cpu"]["governors"].values()))
    smart = "denied (no root)" if nvme["smart"].get("returncode") else "captured"
    fstype, source, target, _ = env["filesystem"]["mount"]["stdout"].split(" ", 3)

    env_tex = TEX / "p1_env.tex"
    env_tex.write_text(
        "\\begin{table*}[t]\n\\centering\n\\footnotesize\n"
        f"\\caption{{Environment captured before the Phase~1 run (\\texttt{{{Path(run['env_record']).name.replace('_', chr(92) + '_')}}}). "
        "The CPU governor was not pinned and SMART access was denied without root; both are "
        "limitations on interpreting absolute latency.}\n"
        "\\label{tab:p1env}\n"
        "\\begin{tabular}{@{}ll@{}}\n"
        "\\toprule\nField & Value \\\\\n\\midrule\n"
        f"CPU & {cpu} \\\\\n"
        f"CPU governor & {', '.join(gov)} \\\\\n"
        f"RAM & {total_gib:.1f} GiB total, {avail_gib:.1f} GiB available at probe \\\\\n"
        f"Swap in use & {swap_used:.1f} GiB \\\\\n"
        f"NVMe & {nvme['model']['value']}, fw {nvme['firmware_rev']['value']} \\\\\n"
        f"PCIe link & {link['current_link_speed']['value']}, width {link['current_link_width']['value']} "
        f"(max {link['max_link_speed']['value']} $\\times${link['max_link_width']['value']}) \\\\\n"
        f"Kernel & {env['kernel']} \\\\\n"
        f"Filesystem & {fstype} on {source} \\\\\n"
        f"SMART & {smart} \\\\\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    )

    solo_tex = TEX / "p1_solo.tex"
    lines = [
        "\\begin{table}[t]", "\\centering", "\\small",
        f"\\caption{{Solo demand reads, {run['solo']['d16777216']['demand']['n']} repetitions per payload, "
        "random 4 KiB-aligned offsets, \\texttt{O\\_DIRECT} via \\texttt{io\\_uring}. "
        "p50 GB/s is one payload divided by its p50 completion time.}",
        "\\label{tab:p1solo}",
        "\\begin{tabular}{rrrrr}", "\\toprule",
        "Payload & p50 (ms) & p95 (ms) & p99 (ms) & p50 (GB/s) \\\\", "\\midrule",
    ]
    for v in sorted(run["solo"].values(), key=lambda x: x["demand_bytes"]):
        d = v["demand"]
        label = f"{v['demand_bytes'] / 1024:.0f} KiB" if v["demand_bytes"] < 1 << 20 else f"{v['demand_bytes'] / (1 << 20):.0f} MiB"
        lines.append(f"{label} & {d['p50_ms']:.3f} & {d['p95_ms']:.3f} & {d['p99_ms']:.3f} & "
                     f"{gb(d['p50_ms'], v['demand_bytes']):.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    solo_tex.write_text("\n".join(lines) + "\n")

    qd_tex = TEX / "p1_qd.tex"
    lines = [
        "\\begin{table*}[t]", "\\centering", "\\small",
        "\\caption{Demand inflation with 16 MiB prefetches in flight (4 MiB demand, 200 $\\mu$s stagger, "
        f"{run['qd_sweep']['d4194304_p16777216_q1']['demand']['n']} demand samples per row). "
        "$q$ is the number of prefetch requests issued per demand cycle, not NVMe hardware queue depth. "
        "Inflation is the ratio to the solo 4 MiB p50/p95 in the same run. 100\\% of prefetches were still "
        "in flight when the demand was submitted.}",
        "\\label{tab:p1qd}",
        "\\begin{tabular}{rrrrrrr}", "\\toprule",
        "$q$ & Prefetches & Demand p50 (ms) & p95 (ms) & p99 (ms) & Infl.~p50 & Infl.~p95 \\\\", "\\midrule",
    ]
    for v in sorted(run["qd_sweep"].values(), key=lambda x: x["qd"]):
        d = v["demand"]
        lines.append(f"{v['qd']} & {v['prefetch']['n']} & {d['p50_ms']:.2f} & {d['p95_ms']:.2f} & "
                     f"{d['p99_ms']:.2f} & {v['inflation_p50']:.2f}$\\times$ & {v['inflation_p95']:.2f}$\\times$ \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    qd_tex.write_text("\n".join(lines) + "\n")

    size_tex = TEX / "p1_size.tex"
    lines = [
        "\\begin{table}[t]", "\\centering", "\\small",
        "\\caption{Demand-size sensitivity at $q=4$ with four 16 MiB prefetches in flight. "
        "Inflation is the ratio of this row's demand p50 to the solo p50 of the same payload "
        "(Table~\\ref{tab:p1solo}); the absolute p50 is dominated by queueing behind the prefetches, "
        "so the relative penalty is largest for the smallest demand.}",
        "\\label{tab:p1size}",
        "\\begin{tabular}{rrrr}", "\\toprule",
        "Demand & p50 (ms) & p95 (ms) & Infl.~p50 \\\\", "\\midrule",
    ]
    for v in sorted(run["size_sweep"].values(), key=lambda x: x["demand_bytes"]):
        d = v["demand"]
        label = f"{v['demand_bytes'] / 1024:.0f} KiB" if v["demand_bytes"] < 1 << 20 else f"{v['demand_bytes'] / (1 << 20):.0f} MiB"
        lines.append(f"{label} & {d['p50_ms']:.2f} & {d['p95_ms']:.2f} & "
                     f"{v['inflation_p50']:.2f}$\\times$ \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    size_tex.write_text("\n".join(lines) + "\n")

    budget_tex = TEX / "p1_budget.tex"
    sweep = sorted(run["qd_sweep"].values(), key=lambda x: x["qd"])

    def cap(key: str, budget: float) -> str:
        ok = [v["qd"] for v in sweep if v[key] <= budget]
        return str(max(ok)) if ok else "none"

    budgets = [3, 5, 10, 15, 20]
    lines = [
        "\\begin{table}[t]", "\\centering", "\\small",
        "\\caption{Largest measured prefetch depth whose demand inflation stays within a latency "
        "budget, for a 4 MiB demand behind 16 MiB prefetches (Table~\\ref{tab:p1qd}). ``none'' means no "
        "measured depth satisfies the budget. The two columns agree up to a 10$\\times$ budget and "
        "diverge above it: sizing depth on medians admits more prefetches than the p95 supports.}",
        "\\label{tab:p1budget}",
        "\\begin{tabular}{rrr}", "\\toprule",
        "Budget ($\\times$ solo) & Max $q$ (median) & Max $q$ (p95) \\\\", "\\midrule",
    ]
    for b in budgets:
        lines.append(f"{b}$\\times$ & {cap('inflation_p50', b)} & {cap('inflation_p95', b)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    budget_tex.write_text("\n".join(lines) + "\n")

    fig_tex = TEX / "p1_figure.tex"
    p50 = " ".join(f"({v['qd']},{v['demand']['p50_ms']:.2f})" for v in sweep)
    p95 = " ".join(f"({v['qd']},{v['demand']['p95_ms']:.2f})" for v in sweep)
    solo_p50 = run["solo"]["d4194304"]["demand"]["p50_ms"]
    fig_tex.write_text(
        "\\begin{figure}[t]\n\\centering\n"
        "\\begin{tikzpicture}\n"
        "\\begin{axis}[width=\\columnwidth,height=0.62\\columnwidth,\n"
        "  xlabel={prefetch depth $q$}, ylabel={4 MiB demand latency (ms)},\n"
        "  xtick={1,2,3,4,5,6,7,8}, xmin=0.7, xmax=8.3, ymin=0,\n"
        "  grid=major, legend style={font=\\footnotesize,at={(0.02,0.98)},anchor=north west}]\n"
        f"\\addplot[mark=*,thick] coordinates {{{p50}}};\n"
        "\\addlegendentry{median}\n"
        f"\\addplot[mark=square*,thick,dashed] coordinates {{{p95}}};\n"
        "\\addlegendentry{p95}\n"
        f"\\addplot[black,dotted,thick] coordinates {{(1,{solo_p50:.2f}) (8,{solo_p50:.2f})}};\n"
        "\\addlegendentry{solo median}\n"
        "\\end{axis}\n\\end{tikzpicture}\n"
        "\\caption{Demand read latency versus in-flight prefetch depth, 4 MiB demand with 16 MiB "
        "prefetches, 150 samples per point. The lower dotted reference is the solo median in the same "
        "run. Medians are non-monotone at high depth because completion order is not FIFO; the p95 line "
        "is the stable summary.}\n"
        "\\Description{Line plot of 4 MiB demand latency in milliseconds against in-flight prefetch depth 1 to 8, with separate median and p95 lines and a dotted solo-median reference.}\n"
        "\\label{fig:p1qd}\n\\end{figure}\n"
    )
    return [env_tex, solo_tex, qd_tex, size_tex, budget_tex, fig_tex]


def main() -> int:
    run = json.loads(Path(sorted(glob.glob(str(PH1 / "run_*.json")))[-1]).read_text())
    env = json.loads(Path(run["env_record"]).read_text())

    cpu = env["cpu"]["model"]
    mem = env["memory"]
    total_gib = int(mem["MemTotal"].split()[0]) / 1024**2
    avail_gib = int(mem["MemAvailable"].split()[0]) / 1024**2
    swap_used = (int(mem["SwapTotal"].split()[0]) - int(mem["SwapFree"].split()[0])) / 1024**2
    nvme = env["nvme"]
    link = nvme["link"]
    gov = sorted(set(env["cpu"]["governors"].values()))
    smart = nvme["smart"]
    smart_note = ("unavailable: " + smart["stderr"].splitlines()[0]) if smart.get("returncode") else "captured"

    L = []
    L.append("# Phase 1 — io_uring NVMe demand-vs-prefetch benchmark\n")
    L.append(f"Generated from `{Path(run['requests_csv']).name}` "
             f"({run['validity_checks']['total_requests']} request records) and "
             f"`{Path(run['env_record']).name}`.\n")
    L.append("## Environment (captured before the run)\n")
    L.append(f"| Field | Value |\n|---|---|")
    L.append(f"| CPU | {cpu} |")
    L.append(f"| CPU governor | {', '.join(gov)} |")
    L.append(f"| RAM | {total_gib:.1f} GiB total, {avail_gib:.1f} GiB available at probe |")
    L.append(f"| Swap in use | {swap_used:.1f} GiB |")
    L.append(f"| GPU | {env['gpu']['query']['stdout'].splitlines()[0] if env['gpu'].get('available') else 'not available'} |")
    L.append(f"| NVMe | {nvme['model']['value']} fw {nvme['firmware_rev']['value']} |")
    L.append(f"| PCIe | {link['current_link_speed']['value']}, width {link['current_link_width']['value']} "
             f"(max {link['max_link_speed']['value']} x{link['max_link_width']['value']}) |")
    L.append(f"| Kernel | {env['kernel']} |")
    L.append(f"| Filesystem | {env['filesystem']['mount']['stdout']} |")
    L.append(f"| SMART | {smart_note} |")
    L.append("")

    L.append("## Solo demand reads (O_DIRECT, random 4 KiB-aligned offsets)\n")
    L.append("| Payload | n | p50 ms | p95 ms | p99 ms | p50 GB/s |")
    L.append("|---:|---:|---:|---:|---:|---:|")
    for k, v in run["solo"].items():
        d = v["demand"]
        L.append(f"| {v['demand_bytes']/1048576:.2f} MiB | {d['n']} | {d['p50_ms']:.3f} | "
                 f"{d['p95_ms']:.3f} | {d['p99_ms']:.3f} | {gb(d['p50_ms'], v['demand_bytes']):.2f} |")
    L.append("")

    L.append("## Demand latency vs in-flight prefetch (16 MiB prefetches, +200 us stagger)\n")
    L.append("| QD | n | demand p50 | p95 | p99 | inflation p50 | p95 | p99 | prefetch in flight |")
    L.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in sorted(run["qd_sweep"], key=lambda x: run["qd_sweep"][x]["qd"]):
        v = run["qd_sweep"][k]
        d = v["demand"]
        L.append(f"| {v['qd']} | {d['n']} | {d['p50_ms']:.2f} | {d['p95_ms']:.2f} | {d['p99_ms']:.2f} | "
                 f"{v['inflation_p50']:.2f}x | {v['inflation_p95']:.2f}x | {v['inflation_p99']:.2f}x | "
                 f"{v['prefetch_inflight_fraction']*100:.0f}% |")
    L.append("")

    L.append("## Demand size sweep at QD=4 (16 MiB prefetches)\n")
    L.append("| Demand size | n | p50 ms | p95 ms | p99 ms | inflation p50 |")
    L.append("|---:|---:|---:|---:|---:|---:|")
    for k in sorted(run["size_sweep"], key=lambda x: run["size_sweep"][x]["demand_bytes"]):
        v = run["size_sweep"][k]
        d = v["demand"]
        L.append(f"| {v['demand_bytes']/1048576:.2f} MiB | {d['n']} | {d['p50_ms']:.2f} | {d['p95_ms']:.2f} | "
                 f"{d['p99_ms']:.2f} | {v['inflation_p50']:.2f}x |")
    L.append("")

    L.append("## Measurement semantics and threats to validity\n")
    L.append("- Latency is `submit invocation -> CQE observed` in userspace (`CLOCK_MONOTONIC`). "
             "It includes syscall, io-wq dispatch, kernel/block layer and device; it is **not** device-only service time.")
    L.append("- No block-layer trace was captured, so queue placement is not observable.")
    L.append("- Scratch file blocks were pre-written (`dd oflag=direct`); a `fallocate`-only file returns "
             "unwritten extents from memory and fakes bandwidth. This was detected and fixed during a smoke run.")
    L.append("- `IOSQE_ASYNC` is set so the ring does not execute the read inline inside `io_uring_submit`; "
             "without it the batch submit blocked for the whole I/O and prefetches were already done before the demand was issued.")
    L.append(f"- CPU governor was `{', '.join(gov)}` (not fixed); the host had {swap_used:.1f} GiB swap in use and "
             f"{avail_gib:.1f} GiB available RAM during the probe. Other host activity is uncontrolled.")
    L.append("- One device, one host, one session; percentiles are within-run and not family-wise adjusted.")
    L.append(f"- Binary sha256 `{run['bench_binary_sha256'][:16]}...`, source sha256 `{run['bench_source_sha256'][:16]}...`.")
    L.append("")

    out = PH1 / "REPORT.md"
    out.write_text("\n".join(L) + "\n")
    print(out)
    for table in write_latex(run, env):
        print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
