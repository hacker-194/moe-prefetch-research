# Changelog: v0.8.0 → v0.9.0

**Date:** 2026-12-10 · **Type:** artifact reconciliation + new experimental phase

## Fixed

- **Restored** `results/contention_measured.json` from its byte-identical copy at
  `results/analysis/contention_recheck_dec09.json` (sha256 `2ca93f38…`, matching
  the v0.8.0 manifest). This alone unblocked 12 tests, `rederive.py`, and the
  paper checks.
- **Regenerated** `results/derived.json` and `latex/generated/*.tex`; all eight
  table hashes match the manifest.
- **`tests/test_experiment4.py`**: skips with an explicit reason when the E4
  harness is absent, instead of raising `FileNotFoundError` at import.
- **`scripts/verify_all_results.py`**: no longer asserts on absent E4/DASA files;
  validates E1–E3 and the DASA 12-cell calibration, and prints
  `NOT BUNDLED: 7/7 …` when replay/E4 artifacts are missing.
- **`scripts/check_paper.py`**: required-file list matches the shipped artifact;
  quarantine checks now verify the ledger in `results/INVALIDATED.md` instead of a
  file that does not exist; version check moved to 0.9.0.
- **`scripts/verify_release.sh`**: guards each experiment directory, reports
  `NOT BUNDLED`, and only builds PDFs when `pdflatex` is available.

## Added

- `experiments/compute_over_memory/`: io_uring per-request benchmark (`uring_bench.c`),
  Phase 1 runner/report/gate check, Phase 2 harness (llama-bench + perplexity with
  `/proc/diskstats` accounting), Phase 3 SVD analysis plus gate check.
- `results/compute_over_memory/`: environment JSON per run, 10,400 Phase 1 request
  rows, Phase 2 run JSON (OLMoE Q4_K_M, PPL 7.698), Phase 3 CSV + JSON (768 SVDs),
  and `FINAL_REPORT.md`.
- `results/INVALIDATED.md`: itemised ledger of invalidated, quarantined and
  unbundled material, including every path the old manifest promised.
- `scripts/make_manifest.py` and `ARTIFACT_MANIFEST_V0.9.0.json`, generated from
  hashes of the files that exist.

## Changed

- `README.md`, `EXPERIMENT_STATUS_V0.9.0.md`, `REPRODUCIBILITY_REPORT_V0.9.0.md`,
  `AUDIT_REPORT_V0.9.0.md`, `LIMITATIONS_AND_FUTURE_WORK.md` rewritten to the true
  artifact boundary; E4 and DASA replay marked **NOT BUNDLED**.
- `pyproject.toml` version `0.9.0`.

## Removed

- v0.8.0 manifest (replaced: it listed 30 non-existent paths).
- False claims that E4 was "physically run", that DASA replay outputs exist, and
  that the legacy 270-row sweep was present.

## Verified

38 tests (36 pass, 1 skip, 0 errors) · `check_paper.py` 236/0 · E1–E3 structure
validated · `check_phase1.py` 11/11 · `check_phase3.py` 3/3 · rederived tables match
recorded hashes.
