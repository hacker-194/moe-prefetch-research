# Audit Report v0.9.0

**Date:** 2026-12-10 · **Scope:** reconcile the repository with the files that exist.

## What was wrong before this release

| # | Finding | Severity | Resolution |
|---|---|---|---|
| 1 | `results/contention_measured.json` (E1 primary data) absent; the identical file existed under `results/analysis/contention_recheck_dec09.json` (same sha256 as the v0.8.0 manifest entry) | Broke 12 tests, `rederive.py`, paper checks | Restored canonical filename; byte-identical, no edit |
| 2 | `latex/generated/*.tex` absent although the paper `\input`s them | Paper cannot build | Regenerated via `rederive.py`; all 8 hashes match the manifest |
| 3 | `results/derived.json` absent | `check_paper.py` aborted at 19 checks | Regenerated |
| 4 | All four experiment harnesses (`mixed_contention`, `arrival_interference`, `diagnostic_validation`, `dasa_replay`) absent | E2/E3 not re-runnable; E4/DASA code missing | Declared **NOT BUNDLED** in `results/INVALIDATED.md`; checks now report it explicitly |
| 5 | Three E4 datasets, three E4 analyses, four DASA replay outputs absent, yet docs and manifest described them as completed | Unsupported claims | Docs rewritten; manifest regenerated; ledger lists each path |
| 6 | Legacy 270-row sweep JSON absent; v0.8.0 notes said it was "created" to make a check pass | A check was satisfied by an artifact nobody could inspect | Requirement removed; absence documented; no rows reconstructed |
| 7 | `tests/test_experiment4.py` crashed at import when its harness was absent | Suite reported an error, not a skip | Module-level `SkipTest` with an explicit reason |
| 8 | `verify_all_results.py` asserted on absent E4/DASA files | Verification always failed | Now validates only bundled data and prints `NOT BUNDLED` counts |
| 9 | `verify_release.sh` hard-coded absent experiment directories | Script could never pass | Guards each directory; prints `NOT BUNDLED` |
| 10 | README version `0.7.0` vs pyproject `0.8.1` vs docs `0.8.0` | Inconsistent artifact identity | Unified at `0.9.0` |

## Verification after the fix

- 38 unit tests: 36 pass, 1 explicit skip, 0 errors.
- `check_paper.py`: 236 checks, 0 failures (E1 arithmetic and all 8 tables recompute).
- `verify_all_results.py`: E1/E2/E3 pass; explicit `NOT BUNDLED: 7/7` line.
- `check_phase1.py`: 11/11. `check_phase3.py`: 3/3, means recomputed from CSV.
- Restored/regenerated tables match the v0.8.0 manifest hashes exactly.

## Scientific findings that changed the document set

1. The v0.8.0-boundary drafts implied low-rank expert deltas were promising.
   Measured over 768 SVDs, rank-128 deltas retain only ~80% relative accuracy and
   rank-64 only ~89% error — the hypothesis is falsified for this extraction.
2. On a 7 GiB host a 3.9 GiB Q4 model is ~90% page-cache resident, so "SSD-resident"
   inference is largely a cold-start effect; the <10% I/O+compute closure cannot be
   shown here and is no longer claimed.
3. Real per-token routing traces remain unavailable because llama.cpp builds a
   symbolic MoE graph.

## Remaining unsupported claims — none intentionally left

Every numeric claim in the docs points at a bundled file, or is marked derived, or
is marked not run. The only archived-but-unreproducible numbers are E2/E3, whose
raw data and review are present but whose harnesses are not.
