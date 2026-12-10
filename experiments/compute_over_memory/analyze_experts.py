#!/usr/bin/env python3
"""Phase 3: measure low-rank redundancy of OLMoE expert weights.

Input: ~/olmoe_experts (per-layer expert_*.bin, 4-bit two's-complement packed,
per-expert scalar scale; decoding convention inferred from the byte histogram and
documented in the report - it was NOT verified against the original fp32 checkpoint).

For each layer and a fixed sample of experts:
  delta_e = W_e - mean(W)                      (shared base = layer-wise mean expert)
  rel_err(r) = ||delta_e - rank_r(delta_e)||_F / ||delta_e||_F
and the byte cost of a rank-r fp16 residual versus the stored 4-bit expert.

Outputs JSON + CSV + a markdown table. No numbers are invented; every value is
computed from the tensors on disk.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.linalg import svds

SRC = Path.home() / "olmoe_experts"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "compute_over_memory" / "phase3"
EMB, FF, N_EXP = 2048, 1024, 64
RANKS = (16, 32, 64, 128)
SAMPLE = (0, 16, 32, 48)


def decode(path: Path) -> np.ndarray:
    o = torch.load(path, map_location="cpu")
    packed = o["packed"].view(torch.uint8).numpy()
    scale = float(o["scale"])
    lo = (packed & 0x0F).astype(np.int8)
    hi = (packed >> 4).astype(np.int8)
    # two's-complement int4 -> signed
    lo = np.where(lo > 7, lo - 16, lo)
    hi = np.where(hi > 7, hi - 16, hi)
    flat = np.stack([lo, hi], axis=1).reshape(-1).astype(np.float32) * scale
    n = int(o["shape"][0])
    assert flat.size == n == 3 * EMB * FF, (flat.size, n)
    return flat.reshape(3, FF, EMB)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    rows: list[dict] = []
    per_layer: list[dict] = []

    for layer in range(16):
        d = SRC / f"layer_{layer}"
        mean = np.zeros((3, FF, EMB), dtype=np.float32)
        t0 = time.time()
        for e in range(N_EXP):
            mean += decode(d / f"expert_{e}.bin")
        mean /= N_EXP
        deltas = {}
        for e in SAMPLE:
            deltas[e] = decode(d / f"expert_{e}.bin") - mean
        print(f"layer {layer:2d}: mean from {N_EXP} experts, sample {SAMPLE} "
              f"({time.time()-t0:.1f}s)")

        for e, W in deltas.items():
            for m in range(3):
                D = W[m]
                total = float(np.sum(D.astype(np.float64) ** 2))
                if total == 0.0:
                    continue
                k = max(RANKS)
                _, s, _ = svds(D, k=k)
                s = np.sort(s)[::-1]
                head = np.cumsum(s.astype(np.float64) ** 2)
                for r in RANKS:
                    err = float(np.sqrt(max(total - head[r - 1], 0.0) / total))
                    rows.append({
                        "layer": layer, "expert": e, "matrix": ("gate", "up", "down")[m],
                        "rank": r, "rel_fro_err": err,
                        "matrix_fro_norm": float(np.sqrt(total)),
                        "sigma_max": float(s[0]),
                    })
        full_expert_bytes = 3 * EMB * FF // 2  # 4-bit packed
        per_layer.append({
            "layer": layer,
            "mean_expert_bytes_fp16": int(mean.nbytes / 2),
            "full_expert_bytes_4bit": full_expert_bytes,
            "rank_bytes_fp16": {str(r): int(3 * r * (EMB + FF) * 2) for r in RANKS},
        })

    import csv
    csv_path = OUT / f"rank_errors_{ts}.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = {}
    for r in RANKS:
        errs = [x["rel_fro_err"] for x in rows if x["rank"] == r]
        summary[str(r)] = {
            "n": len(errs),
            "mean_rel_fro_err": float(np.mean(errs)),
            "median_rel_fro_err": float(np.median(errs)),
            "p95_rel_fro_err": float(np.percentile(errs, 95)),
            "worst_rel_fro_err": float(np.max(errs)),
            "delta_bytes_fp16_per_expert": int(3 * r * (EMB + FF) * 2),
        }

    out = {
        "phase": 3,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": str(SRC),
        "layers": 16, "experts_per_layer": N_EXP, "sampled_experts": list(SAMPLE),
        "matrices": ["gate", "up", "down"],
        "decoding": {
            "format": "int8 tensor holding two 4-bit two's-complement values per byte",
            "scale": "one scalar per expert",
            "verified_against_fp32_checkpoint": False,
            "evidence": "nibble histogram is {0: 83%, 1: 8.4%, 15: 8.5%}; offset-8 decoding "
                        "would place 83% of weights at -8*scale, which is not a weight distribution",
        },
        "base_definition": "layer-wise mean over all 64 experts (shared W_base)",
        "rank_error": summary,
        "per_layer_bytes": per_layer,
        "csv": str(csv_path),
    }
    (OUT / f"analysis_{ts}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
