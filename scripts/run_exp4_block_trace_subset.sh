#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
USER_NAME="${SUDO_USER:-${USER}}"
USER_UID="$(id -u "${USER_NAME}")"
USER_GID="$(id -g "${USER_NAME}")"
TRACE_DIR="${ROOT}/results/experiment4/block_trace"
mkdir -p "${TRACE_DIR}" "${ROOT}/results" "${ROOT}/.cache"

if ! command -v trace-cmd >/dev/null 2>&1; then
  echo "trace-cmd is not installed. Install it with: sudo apt install trace-cmd" >&2
  exit 2
fi

EVENTS="$(sudo trace-cmd list -e)"
for event in block:block_rq_issue block:block_rq_complete; do
  if ! grep -Fxq "${event}" <<<"${EVENTS}"; then
    echo "Required tracepoint is unavailable: ${event}" >&2
    exit 2
  fi
done

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
TRACE_FILE="${TRACE_DIR}/exp4_block_subset_${STAMP}.dat"
JSON_FILE="${TRACE_DIR}/exp4_trace_subset_${STAMP}.json"
SCRATCH_FILE="${ROOT}/.cache/experiment4_multiextent.bin"

# Trace only a small predeclared subset (64/128 MiB at -5/+1 ms, two repeats).
# trace-cmd runs with privileges; runuser keeps the benchmark and project files
# owned by the invoking user. The trace itself is chowned after capture.
sudo trace-cmd record -o "${TRACE_FILE}" \
  -e block:block_rq_issue \
  -e block:block_rq_complete \
  -- runuser -u "${USER_NAME}" -- env HOME="$(getent passwd "${USER_NAME}" | cut -d: -f6)" \
     bash -lc "cd '${ROOT}' && python3 experiments/diagnostic_validation/measure_experiment4.py \\
       --repeats 2 --seed 20261211 \\
       --workload experiments/diagnostic_validation/workload_trace_subset.json \\
       --output '${JSON_FILE}' --scratch '${SCRATCH_FILE}' \\
       --condition-gap-ms 250 --between-pairs-ms 250 --startup-settle-ms 3000"

sudo chown "${USER_UID}:${USER_GID}" "${TRACE_FILE}"
echo "Trace: ${TRACE_FILE}"
echo "Benchmark JSON: ${JSON_FILE}"
echo "Render trace text with: sudo trace-cmd report -i '${TRACE_FILE}' > '${TRACE_FILE%.dat}.txt'"
echo "Reminder: block requests may be merged/split; trace events do not map one-to-one to preadv calls."
