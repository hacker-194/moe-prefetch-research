#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LATEX_DIR="$ROOT/latex"

command -v pdflatex >/dev/null || { echo "pdflatex is required" >&2; exit 2; }

cd "$LATEX_DIR"
for document in main workshop extabstract; do
  echo "Building ${document}.pdf"
  pdflatex -interaction=nonstopmode -halt-on-error "${document}.tex" >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error "${document}.tex" >/dev/null
  test -s "${document}.pdf"
done

for document in main workshop extabstract; do
  echo "--- ${document}.pdf ---"
  pdfinfo "${document}.pdf" | grep -E '^(Pages|Page size|File size):' || true
done
