# Changelog: v0.9.0 → v0.10.0

**Date:** 2026-12-10 · **Type:** paper retarget onto the per-request measurement

## Why

The v0.9.0 paper measured equal-size read pairs and reported a group makespan. Its own
limitations section conceded that this could not show whether a prefetch delays a demand
read: the protocol records no per-request completion time, and a pair makespan is bounded
near twice the solo time by construction. The Phase 1 io_uring dataset, already in the
artifact, answers that question directly. The paper is now built on it.

## Rewritten

- `latex/main.tex` (9 pp including references), `latex/workshop.tex` (4 pp),
  `latex/extabstract.tex` (2 pp), all in ATC 2027 anonymous review format.
  New title and abstract: demand latency as a function of in-flight prefetch depth and
  demand size. Sections: methodology (io_uring, per-request roles and timestamps, validity
  guards), per-request results, "what a group makespan hides", admission model with the
  measured contention factor, reference thresholds, limitations, reproducibility and
  artifact scope, conclusion.
- The equal-size pair protocol is retained only as a contrast. Its table, the reader-count
  matrix, and the 189 MiB anchor comparison are unchanged files
  (`generated/contention.tex`, `queue_depth.tex`, `protocol_compare.tex`, `figures.tex`);
  no number in them was recomputed or re-run.
- Headline result: 4 MiB demand at 1.956 ms p50 solo → 4.87 ms behind one 16 MiB prefetch
  (2.49×) → 19.68 ms behind four (10.06×) → p95 42.80 ms at eight (20.04×). A 256 KiB
  demand behind four prefetches pays 31.35×. The equal-size pair curve reports 3.15 ms for
  the same 4 MiB payload, 6.2× below the per-request demand median.

## Added

- `report_phase1.py` now emits `latex/generated/p1_env.tex`, `p1_solo.tex`, `p1_qd.tex`,
  and `p1_size.tex` from `results/compute_over_memory/phase1/run_*.json`. No table value is
  typed by hand.
- `scripts/check_paper.py`: a new section 1b re-derives every row of the four per-request
  tables from the raw 10,400-row CSV with an independent linear-interpolation percentile
  implementation, checks the log for role coverage, timestamp ordering and 4 KiB alignment,
  and asserts that the paper quotes the measured headline numbers. Checks: 266 pass, 0 fail.
- `EXPERIMENT_STATUS_V0.10.0.md` (renamed from v0.9.0) records P1 as the paper's evidence
  base, with a Paper section naming the generators and checker.
- `latex/generated/p1_budget.tex`: the depth budget, emitted from the same run JSON as the
  other per-request tables. It inverts the depth sweep into the largest measured prefetch
  depth whose inflation stays inside a 3x/5x/10x/15x/20x latency budget. The median and p95
  columns agree up to 10x and diverge above it, so sizing depth on medians admits more
  in-flight prefetches than the tail supports.
- `results/INVALIDATED.md` section 5 records a failed routing-trace attempt: a llama.cpp
  graph callback captured what it named top-k expert selections, but the captured histogram
  was exactly 16 uses of each of 64 experts per layer, so the buffer was reordered or reused.
  The dumper was removed rather than shipped, and no paper number uses it. A
  retry that dumped the router's softmax probabilities instead passed validation
  (probabilities sum to 1, histogram 10.5 sd from uniform, consecutive-token
  Jaccard 0.24) and is bundled as a workload characterization; the paper's
  limitations section reports it without deriving any latency number from it.

## Professional pass

- Removed the rhetorical residue of the previous revision: "the honest summary", "Saturation,
  not linear sharing, is the regime", "not merely imprecise; it answers a different question",
  and the em-dash clause in the size paragraph.
- Retargeted all three documents to ACM SIGOPS ATC 2027 (`acmart` v2.22,
  `[sigplan,10pt,anonymous,review]`, vendored as `latex/acmart.cls` with
  `ACM-Reference-Format.bst`). Anonymous title block, CCS concepts, keywords, PDF
  metadata, and line numbering for review. `mlsys2026.sty` and its vendored
  `fancyhdr.sty` are removed; the placeholder is gone.
- The conclusion states the route-trace attempt and its failure instead of promising it.

## Changed

- Version `0.10.0` in `pyproject.toml`, `moe_offload/__init__.py`, and the checker's
  version assertion.
- `scripts/make_manifest.py` writes `ARTIFACT_MANIFEST_V0.10.0.json`; the v0.9.0 manifest is
  removed rather than left with stale hashes.
- `README.md`: retitled, status table extended with the paper and table generator, and a
  paper section listing the measured quantities.

## Verified

- `scripts/check_paper.py`: 273 checks, 0 failures, including five depth-budget rows
  recomputed from the raw CSV.
- `python3 -m unittest discover -s tests`: 40 tests, 1 explicit skip, 0 errors
  (two cover the routing validator, accepting skew and rejecting a uniform
  assignment).
- `experiments/compute_over_memory/check_phase1.py`: 11/11.
- `scripts/verify_all_results.py`: E1–E3 validated, `NOT BUNDLED: 7/7` for E4/DASA replay.
- `pdflatex` in ATC format: 0 errors, no undefined citations or references, no
  overfull hboxes; `main.pdf` 9 pp, `workshop.pdf` 4 pp, `extabstract.pdf` 2 pp.
  One float page in `main.pdf` is 2.8 pt overfull, which is below visible size.

## Not changed

- No measurement was re-run, no value was re-fit, and no gate verdict was revised: Phase 2
  remains partial and Phase 3 remains a falsified hypothesis.
- E2/E3 measurement harnesses, E4, and DASA replay remain absent; no paper claim depends on
  them. `results/INVALIDATED.md` gained only the routing-trace record (section 5).
