"""CLI for reproducible, measurement-guided MoE SSD admission analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from .criterion import AdmissibilityPlanner, ContentionCurve, MoEModel, ReferenceCompute
from .prefetcher import estimate_lookahead
from .benchmark import run_benchmarks, print_comparison

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIGS = ROOT / "configs"
DEFAULT_CONTENTION = ROOT / "results" / "contention_measured.json"
MODEL_ALIASES = {
    "mixtral": "mixtral-8x7b.json",
    "mixtral-8x7b": "mixtral-8x7b.json",
    "qwen": "qwen1.5-moe-a2.7b.json",
    "qwen1.5-moe-a2.7b": "qwen1.5-moe-a2.7b.json",
    "deepseek": "deepseek-moe-16b.json",
    "deepseek-moe-16b": "deepseek-moe-16b.json",
    "one-trillion": "one-trillion.json",
    "1t": "one-trillion.json",
}
PROFILE_ALIASES = {"laptop": "laptop_reference", "datacenter": "datacenter_reference"}


def load_planner(
    model_name: str,
    profile_name: str,
    config_dir: Path = DEFAULT_CONFIGS,
    curve_path: Path = DEFAULT_CONTENTION,
) -> AdmissibilityPlanner:
    filename = MODEL_ALIASES.get(model_name.lower())
    if filename is None:
        raise ValueError(f"unknown model {model_name!r}; choose from {sorted(MODEL_ALIASES)}")
    profile_key = PROFILE_ALIASES.get(profile_name.lower())
    if profile_key is None:
        raise ValueError(f"unknown reference profile {profile_name!r}; choose laptop or datacenter")
    model = MoEModel.from_json(config_dir / filename)
    profile_data = json.loads((config_dir / "roofline.json").read_text(encoding="utf-8"))
    compute = ReferenceCompute.from_dict(profile_key, profile_data["devices"][profile_key])
    curve = ContentionCurve.from_json(curve_path)
    return AdmissibilityPlanner(model, curve, compute)


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default="mixtral-8x7b", choices=sorted(MODEL_ALIASES))
    parser.add_argument("--profile", default="laptop", choices=sorted(PROFILE_ALIASES))


def cmd_check(args: argparse.Namespace) -> int:
    planner = load_planner(args.model, args.profile, args.config_dir, args.contention_json)
    result = planner.evaluate(args.batch, args.drives)
    summary = planner.summarize(args.max_batch)
    payload: dict[str, Any] = {
        "model": planner.model.name,
        "reference_profile": planner.compute.name,
        "reference_profile_note": planner.compute.note,
        "batch": result.batch,
        "drives": result.drives,
        "payload_bytes_total": result.payload_bytes_total,
        "payload_bytes_per_drive": result.payload_bytes_per_drive,
        "paired_read_completion_ms": result.pair_completion_ms,
        "reference_compute_window_ms": result.compute_window_ms,
        "passes_reference_test": result.admissible_under_reference,
        "upper_range_extrapolation_used": result.extrapolated_high,
        "theta_pair_b1": summary["theta_pair_b1"],
        "theta_pair_b1_extrapolated_high": summary["theta_pair_b1_extrapolated_high"],
        "sufficient_batch_s1": summary["sufficient_batch_s1"],
        "sufficient_batch_s16": summary["sufficient_batch_s16"],
        "sufficient_drives_b1": summary["sufficient_drives_b1"],
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print(f"Model:              {payload['model']}")
    print(f"Reference profile:  {payload['reference_profile']} (assumed, not measured)")
    print(f"Batch / drives:     {result.batch} / {result.drives}")
    print(f"Per-drive payload:  {result.payload_bytes_per_drive / 1e6:.2f} MB")
    print(f"Paired read time:   {result.pair_completion_ms:.3f} ms")
    print(f"Reference window:   {result.compute_window_ms:.3f} ms")
    print(f"Decision:           {'PASSES' if result.admissible_under_reference else 'DOES NOT PASS'}")
    if result.extrapolated_high:
        print("Warning:            linear high-payload extrapolation was used")
    print("This is a reference-model result, not a measured inference result or system crossover.")
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    if args.batch_min <= 0 or args.batch_max < args.batch_min:
        raise ValueError("invalid batch range")
    if args.drive_min <= 0 or args.drive_max < args.drive_min:
        raise ValueError("invalid drive range")
    planner = load_planner(args.model, args.profile, args.config_dir, args.contention_json)
    rows: list[dict[str, Any]] = []
    for batch in range(args.batch_min, args.batch_max + 1):
        for drives in range(args.drive_min, args.drive_max + 1):
            try:
                evaluation = planner.evaluate(batch, drives)
                rows.append({
                    "batch": batch,
                    "drives": drives,
                    "status": "evaluated",
                    "payload_bytes_per_drive": evaluation.payload_bytes_per_drive,
                    "pair_completion_ms": evaluation.pair_completion_ms,
                    "compute_window_ms": evaluation.compute_window_ms,
                    "passes_reference_test": evaluation.admissible_under_reference,
                    "upper_range_extrapolation_used": evaluation.extrapolated_high,
                })
            except ValueError as exc:
                rows.append({"batch": batch, "drives": drives, "status": "uncalibrated", "detail": str(exc)})

    result = {
        "model": planner.model.name,
        "reference_profile": planner.compute.name,
        "assumed_profile_note": planner.compute.note,
        "interpretation": "reference-model sweep only; no prefetch I/O or inference was run",
        "rows": rows,
    }
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {len(rows)} rows to {output}")
    else:
        print("batch,drives,payload_bytes_per_drive,pair_completion_ms,compute_window_ms,status,passes,upper_extrapolated")
        for row in rows:
            print(
                f"{row['batch']},{row['drives']},{row.get('payload_bytes_per_drive','')},"
                f"{row.get('pair_completion_ms','')},{row.get('compute_window_ms','')},"
                f"{row['status']},{row.get('passes_reference_test','')},"
                f"{row.get('upper_range_extrapolation_used','')}"
            )
    return 0


def cmd_lookahead(args: argparse.Namespace) -> int:
    planner = load_planner(args.model, args.profile, args.config_dir, args.contention_json)
    estimate = estimate_lookahead(
        planner,
        batch=args.batch,
        drives=args.drives,
        safety_margin=args.safety_margin,
        configured_max=args.max_lookahead,
    )
    print(f"Required lookahead (reference model): {estimate.required_layers} layers")
    print(f"Available layer budget:               {estimate.available_layers} layers")
    print(f"Paired read completion:               {estimate.pair_completion_ms:.3f} ms")
    print(f"One-layer compute window:              {estimate.one_layer_compute_window_ms:.4f} ms")
    print(f"Within budget:                         {estimate.within_budget}")
    print("Planning estimate only; this package does not execute asynchronous prefetch I/O.")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    import asyncio
    results = asyncio.run(run_benchmarks(
        num_tokens=args.tokens,
        num_layers=args.layers,
        experts_per_layer=args.experts,
        top_k=args.top_k,
        expert_size_mb=args.expert_size_mb,
        compute_time_per_token_ms=args.compute_ms,
    ))
    print_comparison(results)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({k: v.summary() for k, v in results.items()}, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote results to {output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="moe-offload",
        description="Reference-model admission analysis for SSD-resident MoE expert reads",
    )
    parser.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIGS)
    parser.add_argument("--contention-json", type=Path, default=DEFAULT_CONTENTION)
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("check", help="evaluate one batch/drive configuration")
    _common(check)
    check.add_argument("--batch", type=int, default=1)
    check.add_argument("--drives", type=int, default=1)
    check.add_argument("--max-batch", type=int, default=1_000_000)
    check.add_argument("--json", action="store_true")
    check.set_defaults(func=cmd_check)

    sweep = commands.add_parser("sweep", help="export a batch-by-drive reference-model grid")
    _common(sweep)
    sweep.add_argument("--batch-min", type=int, default=1)
    sweep.add_argument("--batch-max", type=int, default=256)
    sweep.add_argument("--drive-min", type=int, default=1)
    sweep.add_argument("--drive-max", type=int, default=16)
    sweep.add_argument("--output", type=Path)
    sweep.set_defaults(func=cmd_sweep)

    lookahead = commands.add_parser("lookahead", help="estimate layer windows for one paired read")
    _common(lookahead)
    lookahead.add_argument("--batch", type=int, default=1)
    lookahead.add_argument("--drives", type=int, default=1)
    lookahead.add_argument("--max-lookahead", type=int, default=2)
    lookahead.add_argument("--safety-margin", type=float, default=1.2)
    lookahead.set_defaults(func=cmd_lookahead)

    benchmark = commands.add_parser("benchmark", help="compare prefetch strategies (simulation)")
    benchmark.add_argument("--tokens", type=int, default=100)
    benchmark.add_argument("--layers", type=int, default=32)
    benchmark.add_argument("--experts", type=int, default=8)
    benchmark.add_argument("--top-k", type=int, default=2)
    benchmark.add_argument("--expert-size-mb", type=float, default=198.18)
    benchmark.add_argument("--compute-ms", type=float, default=5.0)
    benchmark.add_argument("--output", type=Path)
    benchmark.set_defaults(func=cmd_benchmark)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        status = args.func(args)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    raise SystemExit(status)


if __name__ == "__main__":
    main()
