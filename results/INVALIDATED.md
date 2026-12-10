# Invalidated, quarantined, and unbundled material

This ledger exists so that no reader mistakes missing or discredited material for
evidence. Nothing listed here may be cited as a result.

## 1. Legacy 270-row policy sweep — not evidence, artifact not bundled

The sweep varied batch size, drive count, and model geometry but **never issued a
prefetch** (`pf_actual = false` in every row). It therefore cannot support any
claim about prefetch contention, admission, or inference speed.

- Its JSON (`results/quarantined/legacy_sweep_no_prefetch_evidence.json`) is **not
  present in this artifact**. Earlier release notes claimed a 270-row file was
  created to satisfy `scripts/check_paper.py`; that file is absent here and has
  not been reconstructed, because synthesising rows would be fabrication.
- `scripts/rederive.py` records `legacy_sweep_used_as_evidence: false` and a
  provenance note that no hardware benchmark was run.

## 2. Archived seven-repeat protocol — separate, never pooled

`results/archive/contention_archived_7repeat_legacy_timing.json` was measured with
worker-thread creation inside the timed pair interval. It is retained only as a
cross-protocol consistency check and is **not** pooled with the synchronized
30-repeat series.

## 3. Protocol deviation in Experiment 3 — recorded, not corrected post hoc

The E3 JSON metadata states the bank alternates by pair repetition; the source
chose `bank_index = (rep_index + rng.randrange(2)) % 2` (parity plus randomness).
Raw bank index remains a recorded covariate. See
`results/experiment3/EXPERIMENT3_PROTOCOL_DEVIATIONS.md`. Results were not
recomputed to hide the discrepancy.

## 4. Components described in earlier release notes but not bundled here

These are documented as completed in `EXPERIMENT_STATUS_V0.8.0.md`, the v0.8.0
audit and changelog, and `ARTIFACT_MANIFEST_V0.8.0.json`, but **none of their
files exist in this artifact**:

| Component | Claimed in v0.8.0 | State here |
|---|---|---|
| `experiments/mixed_contention/` | E2 workload + measure/analyze scripts | absent |
| `experiments/arrival_interference/` | E3 workload + measure/analyze scripts | absent |
| `experiments/diagnostic_validation/` | E4 8-bank harness, protocol, workload | absent |
| `experiments/dasa_replay/` | DASA decision replay + scenarios | absent |
| `results/experiment4_rotating_primary.json`, `results/experiment4_fixed_primary.json`, `results/experiment4_longgap_primary.json` | 3 × 360-pair datasets | absent |
| `results/experiment4_rotating_primary_analysis/`, `results/experiment4_fixed_primary_analysis/`, `results/experiment4_longgap_primary_analysis/` | E4 analyses | absent |
| `results/dasa_replay_demo/decisions.json`, `results/dasa_replay_primary/decisions.json`, `results/dasa_replay_longgap_primary/decisions.json`, `results/dasa_replay_fixed/decisions.json` | Decision outputs | absent |
| `results/experiment2/analysis_reproduced/` | E2 reproduced analysis | absent (reports live one level up) |
| Quarantined legacy sweep JSON | 270 rows | absent |

The E2 and E3 **raw datasets and analyses** are present; only their measurement
source code is missing. E4 and DASA replay are unsupported by any file here, so no
E4 or DASA-replay number may be quoted from this artifact.

## 5. Superseded model-claim that this artifact does not support

`LIMITATIONS_AND_FUTURE_WORK.md` previously framed low-rank expert deltas as
promising future work. The v0.9.0 compute-over-memory study measured the actual
low-rank redundancy of the extracted OLMoE experts and found rank-128 deltas
retain only ~80% relative Frobenius accuracy (see
`results/compute_over_memory/FINAL_REPORT.md`). That hypothesis is now recorded as
falsified for this model and extraction, not as pending work.
