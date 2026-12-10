#!/usr/bin/env python3
"""Generate ARTIFACT_MANIFEST_V0.10.0.json from the files that actually exist.

Large binary working sets (2 GiB scratch, 3.9 GB GGUF, WikiText copy) are listed
by size only, not hashed, to keep the manifest usable.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ARTIFACT_MANIFEST_V0.10.0.json"
SKIP_DIRS = {".git", "__pycache__", ".ruff_cache", "third_party"}
LARGE = ("results/compute_over_memory/scratch/", "results/compute_over_memory/models/",
         "results/compute_over_memory/data/")
UNBUNDLED = [
    "experiments/mixed_contention/",
    "experiments/arrival_interference/",
    "experiments/diagnostic_validation/",
    "experiments/dasa_replay/",
    "results/experiment4_rotating_primary.json",
    "results/experiment4_fixed_primary.json",
    "results/experiment4_longgap_primary.json",
    "results/experiment4_rotating_primary_analysis/",
    "results/experiment4_fixed_primary_analysis/",
    "results/experiment4_longgap_primary_analysis/",
    "results/dasa_replay_demo/decisions.json",
    "results/dasa_replay_primary/decisions.json",
    "results/dasa_replay_longgap_primary/decisions.json",
    "results/dasa_replay_fixed/decisions.json",
    "results/quarantined/legacy_sweep_no_prefetch_evidence.json",
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    files = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p == OUT or any(part in SKIP_DIRS for part in p.parts):
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(LARGE):
            files.append({"path": rel, "size_bytes": p.stat().st_size,
                          "sha256": None, "note": "large working set; not hashed"})
            continue
        files.append({"path": rel, "size_bytes": p.stat().st_size, "sha256": sha256(p)})
    manifest = {
        "version": "0.10.0",
        "date": time.strftime("%Y-%m-%d"),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "artifact_boundary": {
            "present": ["E1/E2/E3 raw data and analyses", "paper sources and PDFs",
                        "moe_offload/dasa.py", "compute-over-memory phase 1-3 study"],
            "not_bundled": UNBUNDLED,
            "ledger": "results/INVALIDATED.md",
        },
        "file_count": len(files),
        "files": files,
    }
    OUT.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {OUT} ({len(files)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
