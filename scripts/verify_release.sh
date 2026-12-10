#!/usr/bin/env bash
# Release verification for the bundled artifact only.
# Components that earlier release notes claimed but this artifact does not ship
# are reported as NOT BUNDLED instead of being silently skipped or faked.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "== derive paper tables =="
python3 scripts/rederive.py
# rederive.py clears latex/generated, so the per-request tables are written after it.
python3 experiments/compute_over_memory/report_phase1.py

echo "== unit tests =="
python3 -m unittest discover -s tests -v

echo "== paper arithmetic =="
python3 scripts/check_paper.py

echo "== result structure =="
python3 scripts/verify_all_results.py

echo "== compute-over-memory gates =="
python3 experiments/compute_over_memory/check_phase1.py
python3 experiments/compute_over_memory/check_phase3.py

echo "== python syntax =="
python3 -m py_compile moe_offload/*.py scripts/*.py experiments/compute_over_memory/*.py

for d in experiments/mixed_contention experiments/arrival_interference \
         experiments/diagnostic_validation experiments/dasa_replay; do
  if [ -d "$d" ]; then
    python3 -m py_compile "$d"/*.py
    echo "compiled $d"
  else
    echo "NOT BUNDLED: $d (see results/INVALIDATED.md)"
  fi
done

echo "== paper build =="
if command -v pdflatex >/dev/null 2>&1; then
  bash scripts/build_papers.sh
  python3 scripts/check_pdfs.py
else
  echo "NOT RUN: pdflatex unavailable; checked-in PDFs were not rebuilt"
fi

echo "Release verification completed. No fresh SSD benchmark or end-to-end MoE inference was run by this script."
