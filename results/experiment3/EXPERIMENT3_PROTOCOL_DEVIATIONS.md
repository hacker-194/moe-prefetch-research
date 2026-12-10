# Experiment 3 protocol deviations and interpretation notes

This file records a mismatch discovered during independent review of the completed 30-repeat dataset.

## Bank assignment metadata mismatch

The raw JSON `protocol.bank_assignment` field says that bank assignment is alternated by pair repetition. Inspection of the exact measured source and raw bank indices found that the implementation used a randomized parity-based selection (the repetition parity combined with a seeded random bit), not strict alternation.

The raw data are preserved unchanged. The independent review stratifies results by the recorded `bank_index`, and the bank-level sensitivity is included in `independent_review/bank_effects_by_configuration.csv` and `independent_review/order_bank_stratification.csv`.

Do not cite the protocol metadata string as evidence of strict alternation. Experiment 4 must explicitly balance bank/extent assignment within every configuration and record the actual assignment algorithm in both the source and JSON metadata.

## Other constraints

- A paired demand uses the same demand extent in the demand-only and mixed conditions.
- The prefetch reads a separate non-overlapping extent.
- `O_DIRECT` does not flush SSD-internal cache.
- `preadv` invocation-to-return duration is not device-only time.
- User-space syscall overlap does not reveal actual block-layer/NVMe queue placement.
