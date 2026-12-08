#!/usr/bin/env bash
# Reaper: cancel the vLLM job when the trainer reaches a terminal state,
# so a finished or failed trainer never leaves a billing server behind
# (HALO-SPEC-REVIEW-1 P0-4). Started by launch_small.sh with nohup.
# Usage: reaper.sh <vllm_job_id> <trainer_job_id> <record_file>
set -uo pipefail
if [ -n "${HF_VENV_BIN:-}" ] && [ -d "${HF_VENV_BIN}" ]; then export PATH="${HF_VENV_BIN}:$PATH"; fi
VLLM_ID="${1:?usage: reaper.sh <vllm_job_id> <trainer_job_id> <record_file>}"
TRAINER_ID="${2:?usage: reaper.sh <vllm_job_id> <trainer_job_id> <record_file>}"
RECORD="${3:-/dev/null}"
NS_ARGS=()
[ -n "${NAMESPACE:-}" ] && NS_ARGS=(--namespace "${NAMESPACE}")
log() { echo "[reaper $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" >> "${RECORD}"; }
DEADLINE=$(( $(date +%s) + 10800 ))  # 3h hard stop
while [ "$(date +%s)" -lt "${DEADLINE}" ]; do
  # Parse the JSON status: the table output truncates the status column, so
  # grepping it for the stage never matches (found live 2026-12-02: the first
  # trainer died ERROR and the reaper polled on, leaving the vLLM billing).
  STAGE="$(hf jobs inspect "${NS_ARGS[@]}" "${TRAINER_ID}" --format json 2>/dev/null | python3 -c 'import json,sys
try:
    d = json.load(sys.stdin)
    j = d[0] if isinstance(d, list) else d
    print((j.get("status") or {}).get("stage", ""))
except Exception:
    print("")' || true)"
  case "${STAGE}" in
    COMPLETED|ERROR|CANCELED|CANCELLED|DELETED)
      log "trainer ${TRAINER_ID} reached ${STAGE}; cancelling vLLM ${VLLM_ID}"
      hf jobs cancel "${NS_ARGS[@]}" "${VLLM_ID}" >/dev/null 2>&1 || true
      exit 0
      ;;
  esac
  sleep 60
done
log "reaper deadline reached; trainer ${TRAINER_ID} still not terminal — vLLM ${VLLM_ID} NOT auto-cancelled"
