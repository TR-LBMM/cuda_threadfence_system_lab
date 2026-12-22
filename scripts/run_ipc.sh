#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINARY="${FENCE_IPC_BINARY:-${ROOT_DIR}/build/fence_ipc}"
SOCKET_PATH="${1:-/tmp/cuda_threadfence_system_lab.sock}"

if [[ ! -x "${BINARY}" ]]; then
    echo "Build first: make ${BINARY}" >&2
    exit 1
fi

rm -f "${SOCKET_PATH}"
"${BINARY}" server "${SOCKET_PATH}" &
SERVER_PID=$!
cleanup() {
    kill "${SERVER_PID}" 2>/dev/null || true
    rm -f "${SOCKET_PATH}"
}
trap cleanup EXIT

"${BINARY}" client "${SOCKET_PATH}"
wait "${SERVER_PID}"
trap - EXIT
rm -f "${SOCKET_PATH}"
