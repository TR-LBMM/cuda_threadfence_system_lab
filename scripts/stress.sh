#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINARY="${FENCE_LAB_BINARY:-${ROOT_DIR}/build/fence_lab}"
ITERATIONS="${1:-100000}"

"${BINARY}" --case all --mode safe --iterations "${ITERATIONS}"

# Negative controls are expected to be platform-dependent. Do not interpret a
# zero mismatch count as evidence that any of these protocols is correct.
for MODE in none producer-only consumer-only device-only block-only late-flag; do
    "${BINARY}" --case grid --mode "${MODE}" --iterations "${ITERATIONS}"
done

"${BINARY}" --case h2d --mode device-only --iterations "${ITERATIONS}"
"${BINARY}" --case d2h --mode device-only --iterations "${ITERATIONS}"
"${BINARY}" --case dekker --mode none --iterations "${ITERATIONS}"
