#!/usr/bin/env python3
"""Post-build checks for the three generated manuscripts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LATEX = ROOT / "latex"


def command_output(command: list[str]) -> str:
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    return completed.stdout


def check(name: str, condition: bool, failures: list[str]) -> None:
    print(f"[{'PASS' if condition else 'FAIL'}] {name}")
    if not condition:
        failures.append(name)


def main() -> int:
    failures: list[str] = []
    page_counts: dict[str, int] = {}
    expected = {"main": (5, 10), "workshop": (2, 5), "extabstract": (2, 2)}

    for name, (min_pages, max_pages) in expected.items():
        pdf = LATEX / f"{name}.pdf"
        check(f"{name}.pdf exists and is non-empty", pdf.is_file() and pdf.stat().st_size > 20_000, failures)
        if not pdf.is_file():
            continue
        info = command_output(["pdfinfo", str(pdf)])
        pages_line = next((line for line in info.splitlines() if line.startswith("Pages:")), "")
        try:
            page_count = int(pages_line.split(":", 1)[1].strip())
        except (IndexError, ValueError):
            page_count = 0
        page_counts[name] = page_count
        check(
            f"{name}.pdf page count is within {min_pages}-{max_pages}",
            min_pages <= page_count <= max_pages,
            failures,
        )
        text = command_output(["pdftotext", "-layout", str(pdf), "-"])
        check(f"{name}.pdf has extractable text", len(text.strip()) > 1000, failures)
        check(f"{name}.pdf has no replacement glyph", "\ufffd" not in text, failures)
        if name in {"main", "workshop"}:
            check(f"{name}.pdf includes the corrected pair-rate values", all(v in text for v in ("115.132", "1.72", "3.44")), failures)
        check(
            f"{name}.pdf reports the per-request demand inflation",
            all(v in text for v in ("19.68", "10.06", "31.35")),
            failures,
        )
        if name == "main":
            check("main.pdf includes all model results", "Qwen1.5-MoE-A2.7B" in text and "DeepSeek-MoE-16B" in text, failures)
            check("main.pdf documents the separate recheck output", "results/recheck.json" in text, failures)
        if name == "extabstract":
            check("extended abstract fits two pages", page_count == 2, failures)
            check("extended abstract states no end-to-end inference", "end-to-end MoE inference" in text, failures)

    print("\nPDF page counts: " + ", ".join(f"{name}={count}" for name, count in page_counts.items()))
    print(f"PDF CHECK SUMMARY: {len(failures)} failed")
    for failure in failures:
        print(f" - {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
