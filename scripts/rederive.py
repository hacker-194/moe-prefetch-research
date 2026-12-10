#!/usr/bin/env python3
"""Regenerate every paper table and derived-result record from source JSON.

This script performs deterministic calculations only. It does not benchmark an SSD,
run model inference, or simulate an asynchronous prefetch implementation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from moe_offload.criterion import AdmissibilityPlanner, ContentionCurve, MoEModel, ReferenceCompute

CONFIGS = ROOT / "configs"
RESULTS = ROOT / "results"
GENERATED = ROOT / "latex" / "generated"
MODEL_FILES = [
    "qwen1.5-moe-a2.7b.json",
    "mixtral-8x7b.json",
    "deepseek-moe-16b.json",
    "one-trillion.json",
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_table(
    name: str,
    caption: str,
    label: str,
    columns: str,
    header: str,
    rows: list[str],
    table_star: bool = True,
) -> None:
    GENERATED.mkdir(parents=True, exist_ok=True)
    env = "table*" if table_star else "table"
    size = "\\footnotesize" if len(columns) > 7 else "\\small"
    padding = "\\setlength{\\tabcolsep}{3pt}" if len(columns) > 7 else ""
    body = (
        f"\\begin{{{env}}}[t]\n\\centering\n{size}\n{padding}\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
        f"\\begin{{tabular}}{{{columns}}}\n\\toprule\n{header} \\\\\n\\midrule\n"
        + "\n".join(rows)
        + f"\n\\bottomrule\n\\end{{tabular}}\n\\end{{{env}}}\n"
    )
    (GENERATED / name).write_text(body, encoding="utf-8")


def drive_table() -> dict:
    drive = load_json(CONFIGS / "measured-drive.json")
    rows = []
    for key in ("4", "16", "64", "128", "256", "512", "1024", "2048", "4096"):
        sample = drive["raw"][key]
        rows.append(
            f"{key} & {sample['median_ms']:.3f} & {sample['throughput_gb_s']:.3f} & "
            f"{sample['p10_ms']:.3f}--{sample['p90_ms']:.3f} \\\\" 
        )
    write_table(
        "drive.tex",
        "Separate host-NVMe request-size characterization. O\\_DIRECT, queue depth one, "
        "200 samples per size. This request-size sweep is contextual only; its rates are not "
        "substituted for the paired-read service curve.",
        "tab:drive",
        "rrrr",
        "Request (KiB) & Median (ms) & Payload rate (GB/s) & p10--p90 (ms)",
        rows,
    )
    return {
        "device": drive.get("device_model", drive.get("device", "host NVMe")),
        "nominal_sequential_baseline_gbps_provenance_only": drive["bandwidth_gbps"],
        "median_4k_latency_us": drive["latency_us"],
        "note": drive.get("_note", ""),
    }


def model_table(models: dict[str, MoEModel]) -> list[dict]:
    rows, records = [], []
    for filename in MODEL_FILES:
        spec = load_json(CONFIGS / filename)
        model = models[Path(filename).stem]
        payload = model.payload_bytes(1)
        rows.append(
            f"{model.name.replace('Hypothetical ', 'Hyp. ')} & {model.experts_per_layer} & "
            f"{model.top_k} & {model.active_params_per_token / 1e6:.1f} & "
            f"{model.expert_bytes / 1e6:.2f} & {payload / 1e6:.2f} \\\\" 
        )
        records.append({
            "name": model.name,
            "experts_per_layer": model.experts_per_layer,
            "top_k": model.top_k,
            "active_params_per_token": model.active_params_per_token,
            "expert_payload_bytes": model.expert_bytes,
            "batch1_payload_bytes": payload,
            "model_file_note": spec.get("_note", ""),
        })
    write_table(
        "models.tex",
        "Model-layer geometry from the checked-in JSON files at 4.5 bits per parameter. "
        "$P_{tok}$ is the per-token active-parameter proxy; the batch-one payload uses "
        "$U(1)=k$ and assumes no expert is resident.",
        "tab:models",
        "lrrrrr",
        "Model & $E$ & $k$ & $P_{tok}$ (M) & One expert (MB) & $V(1)$ (MB)",
        rows,
    )
    return records


def contention_tables(curve: ContentionCurve) -> list[dict]:
    rows, records = [], []
    for point in curve.points:
        rows.append(
            f"{point.payload_bytes / (1 << 20):.2f} & {point.solo_ms:.4f} & "
            f"{point.pair_ms:.4f} & {point.inflation:.3f} & "
            f"{point.group_window_equivalent_gbps:.2f} & {point.aggregate_pair_gbps:.2f} \\\\" 
        )
        records.append({
            "payload_bytes": point.payload_bytes,
            "solo_ms": point.solo_ms,
            "pair_completion_ms": point.pair_ms,
            "inflation_pair_over_solo": point.inflation,
            "group_window_equivalent_gbps": point.group_window_equivalent_gbps,
            "aggregate_pair_gbps": point.aggregate_pair_gbps,
            "aggregate_gain_over_solo": point.aggregate_gain_over_solo,
        })
    write_table(
        "contention.tex",
        "Fresh Dec.  9 synchronized equal-size pair remeasurement on the Lexar NVMe (30 repeats). "
        "Pair time is group makespan until both reads finish. The group-window-equivalent rate is "
        "one payload divided by that makespan; it is not an individually measured stream rate. "
        "Aggregate rate counts both payloads. Only pair makespan enters the admission model.",
        "tab:contention",
        "rrrrrr",
        "Payload (MiB) & Solo (ms) & Pair makespan (ms) & Inflation & Group-eq. (GB/s) & Aggregate (GB/s)",
        rows,
    )
    return records


def queue_depth_table() -> list[dict]:
    contention = load_json(RESULTS / "contention_measured.json")
    by_chunk: dict[int, dict[int, dict]] = {}
    for row in contention["queue_depth_matrix"]:
        by_chunk.setdefault(int(row["chunk_bytes"]), {})[int(row["qd"])] = row
    rows, records = [], []
    for chunk, cells in sorted(by_chunk.items()):
        if set(cells) != {1, 2, 4, 8}:
            raise ValueError(f"queue-depth data for {chunk} B must contain QD 1, 2, 4, 8")
        label = f"{chunk / 1e6:.2f}" if chunk < 1 << 20 else f"{chunk / (1 << 20):.0f}"
        unit = "MB" if chunk < 1 << 20 else "MiB"
        # Keep the same unit for every row using the explicit KiB/MiB label below.
        label = f"{chunk / 1024:.0f} KiB" if chunk < 1 << 20 else f"{chunk / (1 << 20):.0f} MiB"
        rates = [cells[q]["gbps"] for q in (1, 2, 4, 8)]
        rows.append(f"{label} & " + " & ".join(f"{v:.2f}" for v in rates) + " \\\\")
        records.append({
            "chunk_bytes": chunk,
            "aggregate_gbps_by_qd": {str(q): cells[q]["gbps"] for q in (1, 2, 4, 8)},
            "qd8_over_qd1": rates[-1] / rates[0],
        })
    write_table(
        "queue_depth.tex",
        "Aggregate throughput for fixed-size reads issued by 1, 2, 4, or 8 concurrent blocking "
        "application reader threads. The source field is labelled QD, but this is not a direct "
        "measurement of NVMe hardware submission-queue depth.",
        "tab:qd",
        "lrrrr",
        "Chunk & 1 reader & 2 readers & 4 readers & 8 readers (GB/s)",
        rows,
    )
    return records



def protocol_comparison_table() -> list[dict]:
    old_path = RESULTS / "archive" / "contention_archived_7repeat_legacy_timing.json"
    new_path = RESULTS / "contention_measured.json"
    old = load_json(old_path)
    new = load_json(new_path)
    old_anchor = old.get("anchor") or next(r for r in old["payload_curve"] if int(r["bytes"]) == 198_180_864)
    new_anchor = new.get("anchor") or next(r for r in new["payload_curve"] if int(r["bytes"]) == 198_180_864)
    old_n = 7
    new_n = int(new.get("method", {}).get("repeats", 30))
    records = []
    rows = []
    for label, count, row in (
        ("Archived (legacy timing)", old_n, old_anchor),
        ("Fresh synchronized", new_n, new_anchor),
    ):
        ratio = float(row["pair_ms"]) / float(row["solo_ms"])
        records.append({
            "dataset": label,
            "repeats": count,
            "solo_median_ms": float(row["solo_ms"]),
            "pair_group_makespan_median_ms": float(row["pair_ms"]),
            "pair_over_solo_ratio": ratio,
        })
        rows.append(
            f"{label} & {count} & {float(row['solo_ms']):.4f} & "
            f"{float(row['pair_ms']):.4f} & {ratio:.3f} \\\\" 
        )
    write_table(
        "protocol_compare.tex",
        "189 MiB anchor comparison across two measurement protocols. The archived seven-repeat protocol included worker creation in the timed pair interval; the fresh 30-repeat protocol starts timing after synchronized worker release. The datasets are not pooled.",
        "tab:protocolcompare",
        "lrrrr",
        "Dataset & $n$ & Solo median (ms) & Pair makespan (ms) & Ratio",
        rows,
        table_star=True,
    )
    return records


def boundary_table(models: dict[str, MoEModel], curve: ContentionCurve) -> dict:
    profile_data = load_json(CONFIGS / "roofline.json")
    profiles = {
        key: ReferenceCompute.from_dict(key, value)
        for key, value in profile_data["devices"].items()
    }
    display_names = {
        "laptop_reference": "Laptop reference",
        "datacenter_reference": "Datacenter reference",
    }
    records = {"compute_profiles": profile_data["devices"], "models": []}
    rows: list[str] = []
    for profile_key, compute in profiles.items():
        for filename in MODEL_FILES:
            model_key = Path(filename).stem
            model = models[model_key]
            summary = AdmissibilityPlanner(model, curve, compute).summarize()
            summary["profile_display_name"] = display_names[profile_key]
            summary["profile_parameters_assumed"] = True
            records["models"].append(summary)

            theta_mark = "$^{\\dagger}$" if summary["theta_pair_b1_extrapolated_high"] else ""
            b1 = summary["sufficient_batch_s1"]
            b16 = summary["sufficient_batch_s16"]
            b1_cell = str(b1["batch"]) if b1["batch"] is not None else "--"
            b16_cell = str(b16["batch"]) if b16["batch"] is not None else "--"
            b1_mark = "$^{\\dagger}$" if b1["status"] == "upper_extrapolated" else ""
            b16_mark = "$^{\\dagger}$" if b16["status"] == "upper_extrapolated" else ""
            rows.append(
                f"{display_names[profile_key]} & {model.name.replace('Hypothetical ', 'Hyp. ')} & "
                f"{summary['theta_pair_b1']:.0f}{theta_mark} & "
                f"{summary['pair_completion_b1_ms']:.2f} & "
                f"{summary['compute_window_b1_ms']:.3f} & "
                f"{b1_cell}{b1_mark} & {b16_cell}{b16_mark} \\\\" 
            )
        if profile_key != list(profiles)[-1]:
            rows.append("\\midrule")

    write_table(
        "boundary.tex",
        "Reference-model sufficient admission test. $\\Theta_2$ is a batch-one, bandwidth-only "
        "anchor using the group-window-equivalent accounting rate (one payload divided by pair "
        "group makespan), not an individual stream's measured completion rate. $B_{suff}$ is the first batch passing "
        "$T_2(V(B)/S)\\leq C_{ref}(B)$. A dagger marks linear high-payload extrapolation above "
        "the largest measured pair request (198.18 MB). Compute profiles and multi-drive sharding "
        "are assumptions, not measured GPU or multi-SSD results.",
        "tab:boundary",
        "llrrrrr",
        "Profile & Model & $\\Theta_2$ & $T_2(B=1)$ (ms) & $C_{ref}(1)$ (ms) & "
        "$B_{suff}$, S=1 & $B_{suff}$, S=16",
        rows,
    )
    # A compact one-column version for the extended abstract. Keeping this as a
    # normal, non-floating tabular avoids a stranded two-column float on page 3.
    compact_rows: list[str] = []
    compact_models = {"Mixtral-8x7B", "Hypothetical 1T MoE"}
    for row in records["models"]:
        if row["model"] not in compact_models:
            continue
        profile_short = "L" if row["compute_profile"] == "laptop_reference" else "D"
        model_short = "Mixtral" if row["model"] == "Mixtral-8x7B" else "Hyp. 1T"
        theta_mark = "$^{\\dagger}$" if row["theta_pair_b1_extrapolated_high"] else ""
        b1 = row["sufficient_batch_s1"]
        b16 = row["sufficient_batch_s16"]
        b1_cell = str(b1["batch"]) if b1["batch"] is not None else "--"
        b16_cell = str(b16["batch"]) if b16["batch"] is not None else "--"
        b1_mark = "$^{\\dagger}$" if b1["status"] == "upper_extrapolated" else ""
        b16_mark = "$^{\\dagger}$" if b16["status"] == "upper_extrapolated" else ""
        compact_rows.append(
            f"{profile_short} & {model_short} & {row['theta_pair_b1']:.0f}{theta_mark} & "
            f"{b1_cell}{b1_mark} & {b16_cell}{b16_mark} \\\\" 
        )
    compact_tex = (
        "\\noindent\\textbf{Selected reference thresholds.}\\par\\smallskip\n"
        "\\begin{center}\\scriptsize\\setlength{\\tabcolsep}{3pt}\\renewcommand{\\arraystretch}{1.05}\n"
        "\\begin{tabular}{llrrr}\\toprule\n"
        "P & Model & $\\Theta_2$ & $B_{S=1}$ & $B_{S=16}$ \\\\ \\midrule\n"
        + "\n".join(compact_rows)
        + "\n\\bottomrule\\end{tabular}\\end{center}\n"
        "{\\scriptsize L: laptop reference; D: datacenter reference. A dagger marks an "
        "upper-range extrapolation. The hypothetical 1T model is not a deployed model.}\n"
    )
    (GENERATED / "ext_boundary.tex").write_text(compact_tex, encoding="utf-8")
    return records


def figure_file(curve: ContentionCurve) -> None:
    del curve  # The plotted PNGs are generated from the raw 30-repeat dataset by analyze_dec09.py.
    (GENERATED / "figures.tex").write_text(
        "\\begin{figure*}[t]\n\\centering\n"
        "\\includegraphics[width=0.485\\textwidth]{figures/payload_inflation_dec09.png}\\hfill\n"
        "\\includegraphics[width=0.485\\textwidth]{figures/concurrent_readers_throughput_dec09.png}\n"
        "\\caption{Fresh December 9, 2026 NVMe measurements. Left: pair-group-makespan / solo-median ratio by payload; error bars show percentile-bootstrap intervals for the ratio of separately resampled medians. Right: aggregate throughput versus concurrent blocking application reader count for six fixed chunk sizes. The reader count is not NVMe hardware queue depth.}\n"
        "\\Description{Two side-by-side plots of the December 9 pair measurements: the group-makespan to solo-median ratio by payload, and aggregate throughput versus concurrent application reader count.}\n"
        "\\label{fig:fresh-measurements}\n\\end{figure*}\n",
        encoding="utf-8",
    )


def main() -> None:
    GENERATED.mkdir(parents=True, exist_ok=True)
    for stale in GENERATED.glob("*.tex"):
        stale.unlink()

    models = {
        Path(filename).stem: MoEModel.from_json(CONFIGS / filename)
        for filename in MODEL_FILES
    }
    curve = ContentionCurve.from_json(RESULTS / "contention_measured.json")
    derived = {
        "provenance": {
            "contention_source": "results/contention_measured.json",
            "model_configurations": [f"configs/{name}" for name in MODEL_FILES],
            "compute_profiles": "configs/roofline.json (assumed scenario inputs)",
            "no_hardware_benchmark_run": True,
        },
        "drive_characterization": drive_table(),
        "model_geometry": model_table(models),
        "contention_curve": contention_tables(curve),
        "queue_depth_sweep": queue_depth_table(),
        "protocol_comparison": protocol_comparison_table(),
        "boundary": boundary_table(models, curve),
        "method": {
            "paired_read_interpolation": "log-log interpolation between adjacent measured pair-completion points",
            "high_payload_extrapolation": "linear in payload using final measured pair-completion time per byte",
            "low_payload_extrapolation": "not performed; payloads below 256 KiB are uncalibrated",
            "pair_time_definition": "wall-clock time until both of two equal-sized reads complete",
            "group_window_equivalent_rate": "one read payload divided by pair group makespan; not individually timed stream throughput",
            "aggregate_pair_rate": "two payloads divided by pair group makespan; not a one-stream bandwidth multiplier",
            "multi_drive_assumption": "identical independent drives, evenly sharded payload; not measured",
            "compute_profile": "assumed reference roofline parameters, not measured GPU performance",
            "routing_model": "independent uniform top-k; no expert cache residency",
        },
        "legacy_sweep_used_as_evidence": False,
    }
    figure_file(curve)
    (RESULTS / "derived.json").write_text(json.dumps(derived, indent=2) + "\n", encoding="utf-8")
    print("Generated paper tables/figure:")
    for path in sorted(GENERATED.glob("*.tex")):
        print(f"  {path.relative_to(ROOT)}")
    print(f"Wrote {len(derived['boundary']['models'])} reference-model rows to results/derived.json")
    print("No SSD benchmark or model inference was run; the checked-in Dec. 9 measurements were reused.")


if __name__ == "__main__":
    main()
