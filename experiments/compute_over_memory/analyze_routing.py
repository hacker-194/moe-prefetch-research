#!/usr/bin/env python3
"""Validate and summarize a captured MoE routing trace.

Input is the raw output of ``moe_probe`` (``seq,layer,token,expert,prob``),
where ``seq`` identifies one materialized router-probability tensor. A capture
is accepted only if, for each retained (layer) block, every token carries all
experts and the probabilities sum to 1. The script writes the validated rows and
a statistics JSON, and fails loudly if the routing is uniform, because a
balanced one-hot-per-expert histogram means the tensor read is not router
output (see results/INVALIDATED.md section 5).

Usage:
    python3 analyze_routing.py RAW_PROBS_CSV OUT_DIR
"""
from __future__ import annotations

import collections
import csv
import json
import math
import sys
from pathlib import Path

N_EXPERT_USED = 8  # OLMoE top-8
SUM_TOL = 1e-3


def top_k(probs: dict[int, float], k: int) -> list[int]:
    return [e for e, _ in sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def analyze(raw_path: Path, out_dir: Path) -> dict:
    """Validate one raw probe dump, write the filtered rows and stats, return stats."""
    raw_path = Path(raw_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    blocks: dict[tuple[int, int], dict[int, dict[int, float]]] = collections.defaultdict(
        lambda: collections.defaultdict(dict))
    with raw_path.open(encoding="utf-8") as handle:
        for row in csv.reader(handle):
            seq, layer, token, expert, prob = int(row[0]), int(row[1]), int(row[2]), int(row[3]), float(row[4])
            blocks[(seq, layer)][token][expert] = prob

    # Keep only blocks whose per-token distribution is a complete softmax.
    kept: dict[int, dict[int, dict[int, float]]] = {}
    for (seq, layer), tokens in blocks.items():
        n_expert = {len(d) for d in tokens.values()}
        sums = [sum(d.values()) for d in tokens.values()]
        if len(n_expert) == 1 and max(sums) - min(sums) < SUM_TOL and abs(sums[0] - 1.0) < SUM_TOL:
            kept[layer] = tokens

    if not kept:
        raise ValueError("no complete routing block found: every captured tensor was partial")

    # The final layer is evaluated in its own single-token pass (only the last
    # token needs logits), so it cannot take part in token-sequence statistics.
    n_tokens = max(len(t) for t in kept.values())
    dropped = sorted(layer for layer, tokens in kept.items() if len(tokens) < n_tokens)
    kept = {layer: {t: d for t, d in sorted(tokens.items())[:n_tokens]}
            for layer, tokens in sorted(kept.items()) if len(tokens) >= n_tokens}
    n_expert = len(next(iter(next(iter(kept.values())).values())))

    counts: collections.Counter[int] = collections.Counter()
    for tokens in kept.values():
        for probs in tokens.values():
            counts.update(top_k(probs, N_EXPERT_USED))

    total = sum(counts.values())
    entropy = -sum((v / total) * math.log2(v / total) for v in counts.values())

    shared, jaccard = [], []
    for tokens in kept.values():
        ordered = [tokens[t] for t in sorted(tokens)]
        for a, b in zip(ordered, ordered[1:]):
            ka, kb = set(top_k(a, N_EXPERT_USED)), set(top_k(b, N_EXPERT_USED))
            shared.append(len(ka & kb))
            jaccard.append(len(ka & kb) / len(ka | kb))

    cross_layer = []
    layers = sorted(kept)
    for layer, nxt in zip(layers, layers[1:]):
        for t in range(n_tokens):
            ka = set(top_k(kept[layer][t], N_EXPERT_USED))
            kb = set(top_k(kept[nxt][t], N_EXPERT_USED))
            cross_layer.append(len(ka & kb) / len(ka | kb))

    mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731 - empty guards below
    top1 = [max(probs.values()) for tokens in kept.values() for probs in tokens.values()]
    expected = total / n_expert
    # For a uniform router, each count is ~mean with sd sqrt(mean*(1-1/E)); the
    # largest count must exceed the mean by many standard deviations to count as
    # structured routing rather than a reordered or reused buffer.
    sd = math.sqrt(expected * (1 - 1 / n_expert))
    z_max = (max(counts.values()) - expected) / sd

    valid = len(counts) == n_expert and z_max > 5.0 and entropy < math.log2(n_expert) - 1e-3

    stats = {
        "source": str(raw_path),
        "model": "olmoe-q4_k_m.gguf",
        "n_layers": len(kept),
        "layers": layers,
        "n_tokens": n_tokens,
        "layers_excluded_short_pass": dropped,
        "n_expert": n_expert,
        "n_expert_used": N_EXPERT_USED,
        "selections": total,
        "count_min": min(counts.values()),
        "count_max": max(counts.values()),
        "count_mean": total / n_expert,
        "z_max_over_uniform": z_max,
        "entropy_bits": entropy,
        "entropy_uniform_bits": math.log2(n_expert),
        "consecutive_token_shared_mean": mean(shared),
        "consecutive_token_jaccard_mean": mean(jaccard),
        "adjacent_layer_jaccard_mean": mean(cross_layer),
        "top1_prob_mean": mean(top1),
        "top1_prob_min": min(top1),
        "top1_prob_max": max(top1),
        "validated_non_uniform": valid,
    }

    (out_dir / "routing_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "olmoe_routing_128tok.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["layer", "token", "expert", "prob"])
        for layer, tokens in kept.items():
            for token, probs in tokens.items():
                for expert in sorted(probs):
                    writer.writerow([layer, token, expert, f"{probs[expert]:.9g}"])

    return stats


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    stats = analyze(Path(argv[1]), Path(argv[2]))
    print(json.dumps(stats, indent=2))
    if not stats["validated_non_uniform"]:
        print("\nREJECTED: histogram is consistent with a uniform assignment, not a learned router")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
