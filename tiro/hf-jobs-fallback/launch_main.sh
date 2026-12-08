#!/usr/bin/env bash
# HALO-MAINRUN-SPEC-1: launch the MAIN run (conduct ON) or its STEP-MATCHED CONTROL (conduct OFF).
#   bash launch_main.sh main      # qwen3-4b-gsm8k-wc-main.yaml
#   bash launch_main.sh control   # qwen3-4b-gsm8k-control-main.yaml
# Zero-spend:  DRY_RUN=1 bash launch_main.sh main|control   (prints both job specs, submits nothing)
#
# Every launcher setting below is shared by both arms; only CONFIG, RUN_ID prefix and the network group differ
# (the group only so the two runs can never resolve each other's `vllm` alias). Settings are pinned here, not read
# from the caller's environment, so the two arms cannot drift. The pilot's launch_fallback.sh / trainer-fallback.sh /
# vllm-fallback.sh are reused UNCHANGED; this wrapper only sets their inputs.
#
# Sizing (README "Main run sizing"): 300 steps; save every 100 (checkpoints 100/200/300 = matched K for the
# stress evals); warmup 10; trainer timeout 180m, vLLM 200m (vLLM must outlive the trainer plus its <=15 min
# readiness gate). Worst case per arm = (180+200)/60 h x $5/hr = $31.67.
#
# After submit it starts stop_watch.py (README "Stop rules"), which polls the trainer log every 60 s, writes the
# per-step evidence table, and cancels BOTH jobs on a hard stop rule. Secrets come from .env and are never printed.
set -euo pipefail

ARM="${1:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TS="$(date -u +%Y%m%d-%H%M%S)"
case "${ARM}" in
  main)    export CONFIG="qwen3-4b-gsm8k-wc-main.yaml";      export RUN_ID="halo-main-${TS}"; export GROUP="halo-grpo-main" ;;
  control) export CONFIG="qwen3-4b-gsm8k-control-main.yaml"; export RUN_ID="halo-ctl-${TS}";  export GROUP="halo-grpo-ctl" ;;
  *) echo "usage: [DRY_RUN=1] bash launch_main.sh main|control" >&2; exit 2 ;;
esac

# --- shared, pinned (identical for both arms) ---
export MAX_STEPS=300
export SAVE_STEPS=100
export WARMUP_STEPS=10
export TRAINER_TIMEOUT=180m
export VLLM_TIMEOUT=200m
export WC_MODE=pacer                 # both arms: identical trainer container (control never calls the scorer)
export HALO_WC_PACE_RATE=3.5         # ruling 2 (room 15 #3032)
export HALO_WC_PACE_BACKEND=file
export HALO_WC_MAX_EVENTS_PER_REQUEST=5
export HALO_WC_RATELIMIT_RETRIES=3
unset WC_TIER
export DRY_RUN="${DRY_RUN:-0}"

echo "== ${ARM}: CONFIG=${CONFIG} RUN_ID=${RUN_ID} GROUP=${GROUP} MAX_STEPS=${MAX_STEPS} SAVE_STEPS=${SAVE_STEPS} WARMUP_STEPS=${WARMUP_STEPS} seed=42 TRAINER_TIMEOUT=${TRAINER_TIMEOUT} VLLM_TIMEOUT=${VLLM_TIMEOUT} WC_MODE=${WC_MODE} HALO_WC_PACE_RATE=${HALO_WC_PACE_RATE} =="
[ -f "${SCRIPT_DIR}/${CONFIG}" ] || { echo "FAIL: ${SCRIPT_DIR}/${CONFIG} missing" >&2; exit 1; }

bash "${SCRIPT_DIR}/launch_fallback.sh"
[ "${DRY_RUN}" = "1" ] && exit 0

RECORD_DIR="${RECORD_DIR:-${SCRIPT_DIR}/../../run-records}"; mkdir -p "${RECORD_DIR}"; RECORD="${RECORD_DIR}/${RUN_ID}.txt"
{
  echo "ARM=${ARM} CONFIG=${CONFIG} MAX_STEPS=${MAX_STEPS} SAVE_STEPS=${SAVE_STEPS} WARMUP_STEPS=${WARMUP_STEPS} SEED=42 TRAINER_TIMEOUT=${TRAINER_TIMEOUT} VLLM_TIMEOUT=${VLLM_TIMEOUT} (HALO-MAINRUN-SPEC-1)"
} >> "${RECORD}"
if [ ! -f "${RECORD}" ]; then
  echo "WARNING: run record ${RECORD} missing; stop_watch NOT started. Watch the stop rules by hand (README)." >&2
  exit 0
fi
VLLM_JOB_ID="$(sed -n 's/^VLLM_JOB_ID=//p' "${RECORD}" | head -1)"
TRAINER_JOB_ID="$(sed -n 's/^TRAINER_JOB_ID=//p' "${RECORD}" | head -1)"
case "${TRAINER_JOB_ID}" in
  ""|UNPARSED*)
    echo "WARNING: trainer id unparsed (${TRAINER_JOB_ID:-missing}); stop_watch NOT started. Watch the stop rules by hand (README)." >&2
    exit 0 ;;
esac
case "${VLLM_JOB_ID}" in
  ""|UNPARSED*)
    echo "WARNING: vllm id unparsed (${VLLM_JOB_ID:-missing}); stop_watch NOT started. Watch the stop rules by hand (README)." >&2
    exit 0 ;;
esac
REPO_ROOT="$(git -C "${SCRIPT_DIR}" rev-parse --show-toplevel 2>/dev/null || echo "${SCRIPT_DIR}/../..")"
# The watcher sets up its own hf PATH and reads HF_TOKEN from the repo .env (launch_fallback.sh's env does not reach it).
nohup python3 "${SCRIPT_DIR}/stop_watch.py" --arm "${ARM}" --run-id "${RUN_ID}" \
  --trainer "${TRAINER_JOB_ID}" --vllm "${VLLM_JOB_ID}" --record "${RECORD}" --max-steps "${MAX_STEPS}" \
  --namespace "${NAMESPACE:-}" --env-file "${ENV_FILE:-${REPO_ROOT}/.env}" \
  > "${RECORD_DIR}/${RUN_ID}.watch.log" 2>&1 &
echo "stop_watch started (pid $!): log run-records/${RUN_ID}.watch.log, per-step table run-records/${RUN_ID}.steps.jsonl"
