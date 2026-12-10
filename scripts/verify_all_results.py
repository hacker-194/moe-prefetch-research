#!/usr/bin/env python3
"""Validate provenance of E1/E2/E3 datasets and implementation metadata for E4/DASA.

This script validates files and experiment metadata. It does not recompute a
physical benchmark or prove causality/generalization.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as f:
        value = json.load(f)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value

def check_e1() -> list[str]:
    path = ROOT / "results/analysis/contention_recheck_dec09.json"
    data = load_json(path)
    assert data.get("payload_bytes") == 198180864, "E1 anchor payload mismatch"
    assert data.get("method", {}).get("repeats") == 30, "E1 remeasurement should have 30 repeats"
    assert data.get("measurement_label", "").startswith("fresh synchronized"), "E1 label mismatch"
    return ["E1: fresh synchronized 30-repeat NVMe characterization present"]

def check_e2() -> list[str]:
    path = ROOT / "results/experiment2/mixed_contention_dec09_balanced_30.json"
    data = load_json(path)
    trials = data.get("trials")
    assert isinstance(trials, list) and len(trials) == 30, "E2 should contain 30 paired trials"
    assert data.get("repeats") == 30, "E2 repeats metadata mismatch"
    return ["E2: 30 paired synthetic mixed-I/O trials present"]

def check_e3() -> list[str]:
    path = ROOT / "results/experiment3/raw/arrival_interference_dec10_30.json"
    data = load_json(path)
    assert data.get("complete") is True, "E3 dataset is not marked complete"
    assert data.get("completed_pairs") == 360, "E3 completed-pair count mismatch"
    assert data.get("configuration_count") == 12, "E3 configuration count mismatch"
    assert data.get("repeats_per_configuration") == 30, "E3 repetition count mismatch"
    pairs = data.get("pairs")
    assert isinstance(pairs, list) and len(pairs) == 360, "E3 raw pair array length mismatch"

    by_config: dict[str, list[dict]] = defaultdict(list)
    order_global = Counter()
    for pair in pairs:
        cfg = pair.get("config", {}).get("config_id")
        assert cfg, "E3 pair missing config_id"
        by_config[cfg].append(pair)
        order = pair.get("condition_order")
        assert order in (["demand_only", "mixed"], ["mixed", "demand_only"]), "Invalid E3 condition order"
        order_global["demand_only_first" if order[0] == "demand_only" else "mixed_first"] += 1

        conditions = pair.get("conditions", {})
        assert set(conditions) == {"demand_only", "mixed"}, "E3 pair missing condition"
        d0 = next(r for r in conditions["demand_only"]["requests"] if r.get("request_type") == "demand")
        dm = next(r for r in conditions["mixed"]["requests"] if r.get("request_type") == "demand")
        pf = next(r for r in conditions["mixed"]["requests"] if r.get("request_type") == "prefetch")
        assert d0["offset_bytes"] == dm["offset_bytes"], "Paired E3 demand extent mismatch"
        d0_start, d0_end = d0["offset_bytes"], d0["offset_bytes"] + d0["size_bytes"]
        p_start, p_end = pf["offset_bytes"], pf["offset_bytes"] + pf["size_bytes"]
        assert d0_end <= p_start or p_end <= d0_start, "E3 demand/prefetch extents overlap"

    assert len(by_config) == 12, "E3 config group count mismatch"
    for cfg, group in by_config.items():
        assert len(group) == 30, f"E3 {cfg} should have 30 pairs"
        counts = Counter("demand_only_first" if p["condition_order"][0] == "demand_only" else "mixed_first" for p in group)
        assert counts == {"demand_only_first": 15, "mixed_first": 15}, f"E3 {cfg} condition order not balanced: {counts}"

    expected = {"demand_only_first": 180, "mixed_first": 180}
    assert dict(order_global) == expected, f"E3 global order counts mismatch: {dict(order_global)}"
    assert (ROOT / "results/experiment3/independent_review/EXPERIMENT3_INDEPENDENT_REVIEW.md").is_file()
    assert (ROOT / "results/experiment3/raw/nvme_smart_before_exp3_30.txt").is_file()
    assert (ROOT / "results/experiment3/raw/nvme_smart_after_exp3_30.txt").is_file()
    return [
        "E3: 360 complete raw pairs / 12 configurations / 30 repeats each",
        "E3: 15/15 condition-order balance per configuration; 180/180 global",
        "E3: paired demand extent equality and non-overlapping prefetch extent checks passed",
        "E3: independent review and before/after SMART logs present",
    ]

def check_e4_and_dasa() -> list[str]:
    """Validate only what this artifact ships. E4 and DASA replay were described in
    earlier release notes but their code and outputs are absent; say so explicitly
    instead of asserting on files that do not exist."""
    from moe_offload.dasa import EmpiricalInterferenceModel
    model = EmpiricalInterferenceModel.from_experiment3_json(
        ROOT / "results/experiment3/raw/arrival_interference_dec10_30.json")
    assert len(model.cells) == 12, f"DASA calibration should contain 12 exact E3 cells, got {len(model.cells)}"
    results = ["DASA: 12-cell exact lookup profile built from E3; unknown cells fail closed"]

    unbundled = [
        "experiments/diagnostic_validation/workload.json",
        "experiments/diagnostic_validation/measure_experiment4.py",
        "experiments/diagnostic_validation/analyze_experiment4.py",
        "results/experiment4_rotating_primary.json",
        "results/experiment4_fixed_primary.json",
        "results/experiment4_longgap_primary.json",
        "results/dasa_replay_demo/decisions.json",
    ]
    missing = [p for p in unbundled if not (ROOT / p).exists()]
    if missing:
        results.append(
            f"NOT BUNDLED: {len(missing)}/{len(unbundled)} E4/DASA-replay artifacts absent; "
            "no E4 or replay result is validated or may be quoted from this artifact")
        ledger = (ROOT / "results/INVALIDATED.md").read_text(encoding="utf-8")
        assert "experiments/diagnostic_validation/" in ledger, "absence must be documented in INVALIDATED.md"
    else:
        workload = load_json(ROOT / "experiments/diagnostic_validation/workload.json")
        assert workload["bank_count"] == 8
        demo = load_json(ROOT / "results/dasa_replay_demo/decisions.json")
        assert demo.get("status") == "decision_prototype_only"
        results.append("E4: bundled harness and datasets validated")
    return results

def main() -> int:
    checks = []
    try:
        checks.extend(check_e1())
        checks.extend(check_e2())
        checks.extend(check_e3())
        checks.extend(check_e4_and_dasa())
    except Exception as exc:  # validation CLI should fail with a readable message
        print(f"RESULT VALIDATION FAILED: {exc}", file=sys.stderr)
        return 1
    print("RESULT VALIDATION PASSED")
    for item in checks:
        print(f"[OK] {item}")
    print("Note: these checks validate structure/provenance, not causality or generalization.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
