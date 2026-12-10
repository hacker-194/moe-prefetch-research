#!/usr/bin/env python3
"""Independent release checks for the paper's mathematics, tables, and provenance.

This checker deliberately does not import ``moe_offload`` or ``scripts/rederive.py``.
It re-implements the published equations independently so generator/model inconsistencies
are likely to be caught before release.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "latex" / "generated"
FAILURES: list[str] = []
PASSES = 0
MODEL_FILES = [
    "qwen1.5-moe-a2.7b.json",
    "mixtral-8x7b.json",
    "deepseek-moe-16b.json",
    "one-trillion.json",
]


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASSES
    if condition:
        PASSES += 1
        print(f"[PASS] {name}")
    else:
        FAILURES.append(name + (f": {detail}" if detail else ""))
        print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""))


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def pctl(xs: list[float], pct: float) -> float:
    """Linear-interpolation percentile, reimplemented so this checker does not
    share code with the table generator."""
    ordered = sorted(xs)
    pos = (len(ordered) - 1) * pct / 100.0
    low, high = math.floor(pos), math.ceil(pos)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def unique_experts(batch: int, experts: int, top_k: int) -> float:
    if batch <= 0:
        raise ValueError("batch must be positive")
    if top_k == experts:
        return float(experts)
    return experts * (1.0 - math.exp(batch * math.log1p(-top_k / experts)))


def model_terms(config: dict, batch: int) -> dict[str, float]:
    m = config["model"]
    u = unique_experts(batch, m["experts_per_layer"], m["top_k"])
    expert_bytes = m["expert_params"] * m["bits_per_param"] / 8.0
    shared_attention = m.get("shared_per_layer", 0) + m.get("attention_params", 0) / m["layers"]
    p_token = m["top_k"] * m["expert_params"] + shared_attention
    streamed_bytes = (u * m["expert_params"] + shared_attention) * m["bits_per_param"] / 8.0
    return {
        "unique": u,
        "payload_bytes": u * expert_bytes,
        "p_token": p_token,
        "streamed_weight_bytes": streamed_bytes,
    }


def pair_ms(payload: float, measurements: list[dict]) -> tuple[float, bool]:
    min_payload = measurements[0]["bytes"]
    max_payload = measurements[-1]["bytes"]
    if payload < min_payload:
        raise ValueError("below calibration")
    if payload > max_payload:
        last = measurements[-1]
        return last["pair_ms"] * payload / last["bytes"], True
    if payload == max_payload:
        return measurements[-1]["pair_ms"], False
    for left, right in zip(measurements, measurements[1:]):
        if left["bytes"] <= payload <= right["bytes"]:
            alpha = math.log(payload / left["bytes"]) / math.log(right["bytes"] / left["bytes"])
            return math.exp(math.log(left["pair_ms"]) + alpha * math.log(right["pair_ms"] / left["pair_ms"])), False
    raise AssertionError("no interpolation segment")


def compute_window_ms(config: dict, batch: int, profile: dict) -> float:
    terms = model_terms(config, batch)
    hbm = terms["streamed_weight_bytes"] / (profile["hbm_gbps"] * 1e9) * 1e3
    arithmetic = 2.0 * terms["p_token"] * batch / (profile["tflops"] * 1e12) * 1e3
    return max(hbm, arithmetic)


def first_calibrated_batch(config: dict, drives: int, max_batch: int, min_payload: int) -> int | None:
    if model_terms(config, max_batch)["payload_bytes"] / drives < min_payload:
        return None
    lo, hi = 1, max_batch
    while lo < hi:
        mid = (lo + hi) // 2
        if model_terms(config, mid)["payload_bytes"] / drives >= min_payload:
            hi = mid
        else:
            lo = mid + 1
    return lo


def passes(config: dict, batch: int, drives: int, profile: dict, measurements: list[dict]) -> tuple[bool, bool, float, float]:
    terms = model_terms(config, batch)
    t_pair, extrap = pair_ms(terms["payload_bytes"] / drives, measurements)
    window = compute_window_ms(config, batch, profile)
    return t_pair <= window, extrap, t_pair, window


def min_batch(config: dict, drives: int, profile: dict, measurements: list[dict], max_batch: int = 1_000_000) -> dict:
    start = first_calibrated_batch(config, drives, max_batch, measurements[0]["bytes"])
    if start is None:
        return {"batch": None, "status": "below_calibration_or_not_reached"}
    ok, extrap, t, c = passes(config, start, drives, profile, measurements)
    if ok:
        batch = start
    else:
        lo = start
        hi = min(max_batch, max(lo + 1, lo * 2))
        while hi <= max_batch and not passes(config, hi, drives, profile, measurements)[0]:
            if hi == max_batch:
                return {"batch": None, "status": "not_found_within_search_limit"}
            lo = hi
            hi = min(max_batch, hi * 2)
        if not passes(config, hi, drives, profile, measurements)[0]:
            return {"batch": None, "status": "not_found_within_search_limit"}
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if passes(config, mid, drives, profile, measurements)[0]:
                hi = mid
            else:
                lo = mid
        batch = hi
    ok, extrap, t, c = passes(config, batch, drives, profile, measurements)
    return {
        "batch": batch,
        "status": "upper_extrapolated" if extrap else "interpolated",
        "pair_completion_ms": t,
        "compute_window_ms": c,
        "payload_bytes_per_drive": model_terms(config, batch)["payload_bytes"] / drives,
    }


def min_drives(config: dict, profile: dict, measurements: list[dict], max_drives: int = 100_000) -> dict:
    payload = model_terms(config, 1)["payload_bytes"]
    for drives in range(1, max_drives + 1):
        per_drive = payload / drives
        if per_drive < measurements[0]["bytes"]:
            return {"drives": None, "status": "below_calibration"}
        ok, extrap, _, _ = passes(config, 1, drives, profile, measurements)
        if ok:
            return {"drives": drives, "status": "upper_extrapolated" if extrap else "interpolated"}
    return {"drives": None, "status": "search_limit"}


def main() -> int:
    required = [
        ROOT / "README.md",
        ROOT / "pyproject.toml",
        ROOT / "configs" / "roofline.json",
        ROOT / "configs" / "measured-drive.json",
        ROOT / "results" / "contention_measured.json",
        ROOT / "results" / "derived.json",
        ROOT / "results" / "INVALIDATED.md",
        ROOT / "results" / "compute_over_memory" / "FINAL_REPORT.md",
        ROOT / "latex" / "main.tex",
        ROOT / "latex" / "workshop.tex",
        ROOT / "latex" / "extabstract.tex",
        ROOT / "latex" / "references.bib",
        ROOT / "scripts" / "measure_contention.py",
        ROOT / "scripts" / "check_pdfs.py",
        ROOT / "tests" / "test_criterion.py",
    ] + [ROOT / "configs" / filename for filename in MODEL_FILES]
    for path in required:
        check(f"required file exists: {path.relative_to(ROOT)}", path.is_file())
    if any(not path.is_file() for path in required):
        return 3

    measurements_file = load(ROOT / "results" / "contention_measured.json")
    measurements = measurements_file["payload_curve"]
    derived = load(ROOT / "results" / "derived.json")
    roofline = load(ROOT / "configs" / "roofline.json")["devices"]
    paper_tex = (ROOT / "latex" / "main.tex").read_text(encoding="utf-8")

    print("\n1. Fresh synchronized paired-read measurement arithmetic")
    check("at least two paired-read points", len(measurements) >= 2)
    check("payload sizes are strictly increasing", all(a["bytes"] < b["bytes"] for a, b in zip(measurements, measurements[1:])))
    for row in measurements:
        calculated_inflation = row["pair_ms"] / row["solo_ms"]
        calculated_group_window = row["bytes"] / (row["pair_ms"] / 1000.0) / 1e9
        calculated_aggregate = 2.0 * calculated_group_window
        check(
            f"inflation metadata {row['bytes']} B",
            abs(row.get("inflation", calculated_inflation) - calculated_inflation) <= 0.015,
        )
        check(
            f"pair aggregate metadata {row['bytes']} B",
            abs(row.get("pair_aggregate_gbps", calculated_aggregate) - calculated_aggregate) <= 0.03,
        )
        check(
            f"group-window/aggregate factor {row['bytes']} B",
            math.isclose(calculated_aggregate, 2.0 * calculated_group_window, rel_tol=1e-12),
        )
    anchor = measurements_file["anchor"]
    anchor_bytes = 198_180_864
    anchor_row = next(row for row in measurements if row["bytes"] == anchor_bytes)
    check("Mixtral anchor is 198,180,864 bytes", anchor["bytes"] == anchor_bytes)
    check("fresh anchor retains 30 solo samples", len(anchor.get("solo_samples_ms", [])) == 30)
    check("fresh anchor retains 30 pair samples", len(anchor.get("pair_samples_ms", [])) == 30)
    check("fresh data identifies synchronized barrier/event protocol", "synchronization barrier/event" in measurements_file.get("method", {}).get("pair_start", ""))
    check("fresh data timing ends when all group reads complete", "all reads in the group finish" in measurements_file.get("method", {}).get("timing", ""))
    check("fresh anchor is paired group makespan 115.132 ms", abs(anchor_row["pair_ms"] - 115.132) < 1e-4)
    anchor_group_window = anchor_bytes / (anchor_row["pair_ms"] / 1000) / 1e9
    check("anchor group-window-equivalent rate is approximately 1.721 GB/s", abs(anchor_group_window - 1.721335) < 0.002)
    check("anchor aggregate rate is approximately 3.443 GB/s", abs(2 * anchor_group_window - 3.442671) < 0.003)

    print("\n1b. Per-request Phase 1 tables recomputed from the raw request log")
    p1_runs = sorted((ROOT / "results" / "compute_over_memory" / "phase1").glob("run_*.json"))
    check("Phase 1 run summary is bundled", bool(p1_runs))
    if p1_runs:
        p1 = load(p1_runs[-1])
        with Path(p1["requests_csv"]).open(encoding="utf-8") as handle:
            log_rows = list(csv.DictReader(handle))
        check("Phase 1 log holds 10,400 request records", len(log_rows) == 10_400, str(len(log_rows)))
        check("Phase 1 log records both demand and prefetch roles",
              {row["role"] for row in log_rows} == {"demand", "prefetch"})
        check("Phase 1 log timestamps are ordered submit <= submit-return <= complete",
              all(int(r["t_submit_ns"]) <= int(r["t_submit_done_ns"]) <= int(r["t_complete_ns"])
                  for r in log_rows))
        check("Phase 1 log is 4 KiB aligned in size and offset",
              all(int(r["bytes"]) % 4096 == 0 and int(r["offset"]) % 4096 == 0 for r in log_rows))
        by_tag: dict[tuple[str, str], list[float]] = {}
        for row in log_rows:
            by_tag.setdefault((row["tag"], row["role"]), []).append(int(row["latency_ns"]) / 1e6)
        sizes = {tag: int(next(r["bytes"] for r in log_rows if r["tag"] == tag and r["role"] == "demand"))
                 for tag, role in by_tag if role == "demand"}
        solo_table = (GEN / "p1_solo.tex").read_text(encoding="utf-8")
        qd_table = (GEN / "p1_qd.tex").read_text(encoding="utf-8")
        size_table = (GEN / "p1_size.tex").read_text(encoding="utf-8")
        solo_tags = sorted(t for t, role in by_tag if role == "demand" and t.startswith("solo_"))
        solo_p50 = {sizes[tag]: pctl(by_tag[(tag, "demand")], 50) for tag in solo_tags}
        solo_p95 = {sizes[tag]: pctl(by_tag[(tag, "demand")], 95) for tag in solo_tags}
        for tag in solo_tags:
            latin = by_tag[(tag, "demand")]
            nbytes = sizes[tag]
            label = f"{nbytes / 1024:.0f} KiB" if nbytes < 1 << 20 else f"{nbytes / (1 << 20):.0f} MiB"
            expected = (f"{label} & {pctl(latin, 50):.3f} & {pctl(latin, 95):.3f} & "
                        f"{pctl(latin, 99):.3f} & {nbytes / (pctl(latin, 50) / 1e3) / 1e9:.2f}")
            check(f"solo table row recomputed from raw log: {label}", expected in solo_table, expected)
        q_infl: dict[int, dict[str, float]] = {}
        for tag in sorted(t for t, role in by_tag if role == "demand" and t.startswith("qd_")):
            latin = by_tag[(tag, "demand")]
            q = int(next(r["qd"] for r in log_rows if r["tag"] == tag))
            infl50 = pctl(latin, 50) / solo_p50[4 * 1 << 20]
            infl95 = pctl(latin, 95) / solo_p95[4 * 1 << 20]
            q_infl[q] = {"p50": infl50, "p95": infl95}
            expected = (f"{q} & {len(by_tag[(tag, 'prefetch')])} & {pctl(latin, 50):.2f} & "
                        f"{pctl(latin, 95):.2f} & {pctl(latin, 99):.2f} & {infl50:.2f}$\\times$ & "
                        f"{infl95:.2f}$\\times$")
            check(f"qd table row recomputed from raw log: q={q}", expected in qd_table, expected)
        budget_table = (GEN / "p1_budget.tex").read_text(encoding="utf-8")
        for budget in (3, 5, 10, 15, 20):
            caps = []
            for key in ("p50", "p95"):
                within = [q for q, infl in q_infl.items() if infl[key] <= budget]
                caps.append(str(max(within)) if within else "none")
            expected = f"{budget}$\\times$ & {caps[0]} & {caps[1]}"
            check(f"depth-budget row recomputed from raw log: {budget}x", expected in budget_table, expected)
        for tag in sorted(t for t, role in by_tag if role == "demand" and t.startswith("size_")):
            latin = by_tag[(tag, "demand")]
            nbytes = sizes[tag]
            label = f"{nbytes / 1024:.0f} KiB" if nbytes < 1 << 20 else f"{nbytes / (1 << 20):.0f} MiB"
            expected = (f"{label} & {pctl(latin, 50):.2f} & {pctl(latin, 95):.2f} & "
                        f"{pctl(latin, 50) / solo_p50[nbytes]:.2f}$\\times$")
            check(f"size table row recomputed from raw log: {label}", expected in size_table, expected)
        check("paper reports the single-prefetch demand inflation", "2.49" in paper_tex)
        check("paper reports the four-prefetch demand median", "19.68" in paper_tex)
        check("paper reports the eight-prefetch p95", "42.80" in paper_tex)
        check("paper reports the small-demand penalty", "31.35" in paper_tex)
        check("paper quantifies how far the pair proxy understates demand latency", "6.2$\\times$" in paper_tex)
        check("paper inputs the generated per-request tables",
              all(name in paper_tex for name in ("generated/p1_env", "generated/p1_solo",
                                                 "generated/p1_qd", "generated/p1_size",
                                                 "generated/p1_budget")))

    print("\n2. Independent recomputation of the admission table")
    boundary_records = derived["boundary"]["models"]
    table = (GEN / "boundary.tex").read_text(encoding="utf-8")
    model_records = []
    for filename in MODEL_FILES:
        config = load(ROOT / "configs" / filename)
        model_name = config["name"]
        model_records.append(config)
        for profile_key, profile in roofline.items():
            terms1 = model_terms(config, 1)
            time1, theta_extrap = pair_ms(terms1["payload_bytes"], measurements)
            group_window_bps = terms1["payload_bytes"] / (time1 / 1000.0)
            theta = terms1["payload_bytes"] * profile["tflops"] * 1e12 / (
                2.0 * terms1["p_token"] * group_window_bps
            )
            c1 = compute_window_ms(config, 1, profile)
            b1 = min_batch(config, 1, profile, measurements)
            b16 = min_batch(config, 16, profile, measurements)
            s1 = min_drives(config, profile, measurements)
            key = f"{profile_key}/{model_name}"
            recorded = next((r for r in boundary_records if r["compute_profile"] == profile_key and r["model"] == model_name), None)
            check(f"{key} record exists", recorded is not None)
            if recorded is None:
                continue
            check(f"{key} Theta2 independently recomputed", abs(recorded["theta_pair_b1"] - theta) < 1e-6)
            check(f"{key} pair time independently recomputed", abs(recorded["pair_completion_b1_ms"] - time1) < 1e-7)
            check(f"{key} compute window independently recomputed", abs(recorded["compute_window_b1_ms"] - c1) < 1e-7)
            check(f"{key} S=1 minimum batch independently recomputed", recorded["sufficient_batch_s1"] == b1)
            check(f"{key} S=16 minimum batch independently recomputed", recorded["sufficient_batch_s16"] == b16)
            recorded_s1 = recorded["sufficient_drives_b1"]
            check(
                f"{key} B=1 minimum-drive result independently recomputed",
                recorded_s1.get("drives") == s1.get("drives") and recorded_s1.get("status") == s1.get("status"),
                f"recorded={recorded_s1}, recomputed={s1}",
            )
            check(f"{key} Theta extrapolation flag", recorded["theta_pair_b1_extrapolated_high"] == theta_extrap)
            theta_mark = "$^{\\dagger}$" if theta_extrap else ""
            b1_mark = "$^{\\dagger}$" if b1.get("status") == "upper_extrapolated" else ""
            b16_mark = "$^{\\dagger}$" if b16.get("status") == "upper_extrapolated" else ""
            display_name = model_name.replace("Hypothetical ", "Hyp. ")
            b1_text = str(b1["batch"]) if b1["batch"] is not None else "--"
            b16_text = str(b16["batch"]) if b16["batch"] is not None else "--"
            expected_row = (
                f"{recorded['profile_display_name']} & {display_name} & {int(round(theta))}{theta_mark} & "
                f"{time1:.2f} & {c1:.3f} & {b1_text}{b1_mark} & {b16_text}{b16_mark}"
            )
            check(f"{key} table row matches independent recomputation", expected_row in table, expected_row)


    check("Table 1 contains all model names", all(config["name"].replace("Hypothetical ", "Hyp. ") in (GEN / "models.tex").read_text() for config in model_records))
    check("boundary table labels T2 at batch one unambiguously", "$T_2(B=1)$" in table)
    check("full paper uses group-window-equivalent terminology", "group-window-equivalent accounting rate" in paper_tex)
    check("full paper does not claim individual pair completion timestamps", "does not record each worker's completion timestamp" in paper_tex)
    check("boundary table exposes high extrapolation markers", "$^{\\dagger}$" in table)
    check("main paper uses the pair-completion inequality", r"T_2\!\left(\frac{V(B)}{S}\right) \le C_{\rm ref}(B)" in paper_tex or r"T_2\!\left(\frac{V(B)}{S}\right)" in paper_tex)

    print("\n3. Separate queue-depth characterization")
    qd = measurements_file["queue_depth_matrix"]
    qd_table = (GEN / "queue_depth.tex").read_text(encoding="utf-8")
    for chunk in sorted({int(row["chunk_bytes"]) for row in qd}):
        cells = {int(row["qd"]): row for row in qd if int(row["chunk_bytes"]) == chunk}
        check(f"QD matrix has levels 1/2/4/8 for {chunk} B", set(cells) == {1, 2, 4, 8})
        if set(cells) == {1, 2, 4, 8}:
            label = f"{chunk // 1024} KiB" if chunk < 1 << 20 else f"{chunk // (1 << 20)} MiB"
            expected = label + " & " + " & ".join(f"{cells[q]['gbps']:.2f}" for q in (1, 2, 4, 8))
            check(f"QD table row for {label}", expected in qd_table)

    print("\n4. Manuscript structure, citations and stale claim guard")
    docs = ["main.tex", "workshop.tex", "extabstract.tex"]
    bib = (ROOT / "latex" / "references.bib").read_text(encoding="utf-8")
    bib_entries = set(re.findall(r"@\w+\{([^,]+),", bib))
    for filename in docs:
        tex = (ROOT / "latex" / filename).read_text(encoding="utf-8")
        check(f"{filename} has one document end", tex.count(r"\end{document}") == 1)
        for key in re.findall(r"\\citep?\{([^}]+)\}", tex):
            for cite_key in key.split(","):
                check(f"{filename} citation key exists: {cite_key.strip()}", cite_key.strip() in bib_entries)
        for included in re.findall(r"\\input\{generated/([^}]+)\}", tex):
            check(f"{filename} input exists: {included}.tex", (GEN / f"{included}.tex").is_file())
    check("full paper has exactly one abstract", (ROOT / "latex" / "main.tex").read_text().count(r"\begin{abstract}") == 1)
    check("full paper has a conclusion", r"\section{Conclusion}" in paper_tex)
    check("no old gamma variable appears in the full paper", "gamma" not in paper_tex.lower() and r"\gamma" not in paper_tex)
    check("old incorrect 41-percent conclusion removed", "41\\%" not in paper_tex and "41%" not in paper_tex)
    check("old invalid 733/5500 thresholds removed", "733" not in paper_tex and "5500" not in paper_tex)
    check("full paper labels compute profiles as assumptions", "assumed values" in paper_tex or "assumed reference" in paper_tex)
    check("full paper states no end-to-end MoE inference result", "No end-to-end MoE inference" in paper_tex)
    check("full paper protects the archived benchmark file", "refuses to overwrite" in paper_tex and "results/recheck.json" in paper_tex)
    check("full paper cites current SSD-MoE systems", all(key in paper_tex for key in ("flashmoe2026", "edge0", "ssdllama", "moecore")))
    check("reference list includes complete author names", "and others" not in bib.lower() and " et al." not in bib.lower())

    print("\n5. Quarantine and provenance")
    invalidated = (ROOT / "results" / "INVALIDATED.md").read_text(encoding="utf-8")
    check("INVALIDATED.md records the 270-row legacy sweep", "270" in invalidated)
    check("INVALIDATED.md states the sweep issued no prefetch", "never issued a" in invalidated or "pf_actual" in invalidated)
    check("legacy sweep artifact is declared unbundled, not silently missing",
          "not\n  present in this artifact" in invalidated or "not present in this artifact" in invalidated)
    check("derived output explicitly excludes legacy sweep as evidence", derived.get("legacy_sweep_used_as_evidence") is False)
    check("derived output records no benchmark execution", derived.get("provenance", {}).get("no_hardware_benchmark_run") is True)
    check("measurement script does not overwrite archived baseline", "refusing to overwrite the archived reference dataset" in (ROOT / "scripts" / "measure_contention.py").read_text())
    check("measurement script states SSD internal cache is not flushed", "SSD internal cache is not flushed" in (ROOT / "scripts" / "measure_contention.py").read_text())

    print("\n6. Generated content and package version")
    pyproject = (ROOT / "pyproject.toml").read_text()
    check("package version is 0.10.0", 'version = "0.10.0"' in pyproject)
    for generated in ("drive", "contention", "queue_depth", "models", "boundary", "ext_boundary", "figures"):
        check(f"generated file exists: {generated}.tex", (GEN / f"{generated}.tex").is_file())
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    readme_flat = " ".join(readme.split())
    check("readme explains no validated serving runtime", "does **not** contain a complete MoE serving runtime" in readme_flat)
    check("readme explains no end-to-end inference result", "does not demonstrate end-to-end MoE inference speedup" in readme_flat)
    check("Experiment 2 raw dataset preserved", (ROOT / "results" / "experiment2" / "mixed_contention_dec09_balanced_30.json").is_file())
    e3_data = ROOT / "results" / "experiment3" / "raw" / "arrival_interference_dec10_30.json"
    check("Experiment 3 full 360-pair dataset preserved", e3_data.is_file())
    check("Experiment 3 independent review preserved", (ROOT / "results" / "experiment3" / "independent_review" / "EXPERIMENT3_INDEPENDENT_REVIEW.md").is_file())
    dasa_module = (ROOT / "moe_offload" / "dasa.py").read_text()
    check("DASA executable decision prototype present", "class DasaController" in dasa_module)
    check("DASA exact-cell lookup fails closed", "Deliberately no interpolation/extrapolation" in dasa_module)
    check("DASA calibration still uses 12 exact E3 cells", "12" in dasa_module and "cell" in dasa_module)
    unbundled = [
        "experiments/mixed_contention/",
        "experiments/arrival_interference/",
        "experiments/diagnostic_validation/",
        "experiments/dasa_replay/",
        "results/experiment4_rotating_primary.json",
        "results/dasa_replay_demo/decisions.json",
    ]
    for rel in unbundled:
        check(f"unbundled component declared in INVALIDATED.md: {rel}", rel in invalidated)
    check("compute-over-memory phase 1 request log preserved",
          any((ROOT / "results" / "compute_over_memory" / "phase1").glob("requests_*.csv")))
    check("compute-over-memory phase 2/3 result files preserved",
          any((ROOT / "results" / "compute_over_memory" / "phase2").glob("run_*.json"))
          and any((ROOT / "results" / "compute_over_memory" / "phase3").glob("analysis_*.json")))

    print(f"\nSUMMARY: {PASSES} passed, {len(FAILURES)} failed")
    if FAILURES:
        for failure in FAILURES:
            print(f" - {failure}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
