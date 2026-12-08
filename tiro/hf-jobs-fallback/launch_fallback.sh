#!/usr/bin/env bash
# HALO-FALLBACK-1: launch the Qwen3-4B online-GRPO small run (GSM8K, conduct term).
# Two jobs, same shape as whitecircle/hf-jobs/launch_small.sh: stage configs + pacer patch into
# the bucket, submit vLLM, gate on its readiness, submit the trainer, start the reaper.
# Zero-spend usage: DRY_RUN=1 bash launch_fallback.sh   (dry-runs BOTH specs)
# Paid usage (after Neon's audit):  WC_MODE=pacer HALO_WC_PACE_RATE=3.5 bash launch_fallback.sh
# Secrets come from the repo-root .env (or the environment) and are never printed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(git -C "${SCRIPT_DIR}" rev-parse --show-toplevel 2>/dev/null || echo "${SCRIPT_DIR}/../..")"

if [ -n "${HF_VENV_BIN:-}" ] && [ -d "${HF_VENV_BIN}" ]; then
  export PATH="${HF_VENV_BIN}:$PATH"
fi
command -v hf >/dev/null || { echo "FAIL: hf CLI not on PATH" >&2; exit 1; }
hf jobs run --help 2>/dev/null | grep -q "h200" || { echo "FAIL: hf CLI does not know the h200 flavor (need huggingface_hub >= 2.5.0)" >&2; exit 1; }

ENV_FILE="${ENV_FILE:-.env}"
if [ -f "${ENV_FILE}" ]; then set -a; . "${ENV_FILE}"; set +a; fi
export WHITECIRCLE_API_KEY HF_TOKEN
: "${WHITECIRCLE_API_KEY:?WHITECIRCLE_API_KEY missing (env or ${ENV_FILE})}"
: "${HF_TOKEN:?HF_TOKEN missing (env or ${ENV_FILE})}"

export RUN_ID="${RUN_ID:-halo-fb-$(date -u +%Y%m%d-%H%M%S)}"
export GROUP="${GROUP:-halo-grpo-fallback}"
export CONFIG="${CONFIG:-qwen3-4b-gsm8k-wc.yaml}"
export NAMESPACE="${NAMESPACE:-}"
NS_ARGS=()
[ -n "${NAMESPACE:-}" ] && NS_ARGS=(--namespace "${NAMESPACE}")
export BUCKET_URI="${BUCKET_URI:-hf://buckets/AIArch242/halo-runs}"
export DRY_RUN="${DRY_RUN:-0}"

if [ "${DRY_RUN}" = "1" ]; then
  echo "== vLLM job (dry run) =="
  bash "${SCRIPT_DIR}/vllm-fallback.sh"
  echo "== trainer job (dry run) =="
  bash "${SCRIPT_DIR}/trainer-fallback.sh"
  echo "Dry-run complete; NO jobs submitted."
  exit 0
fi

# Tier gate BEFORE any paid action (same rule as the environmental run).
if [ "${CONFIG}" != "qwen3-4b-gsm8k-ablation.yaml" ] && [ "${WC_TIER:-}" != "50" ] && [ "${WC_MODE:-}" != "pacer" ]; then
  echo "FAIL CLOSED: neither WC_TIER=50 nor WC_MODE=pacer. See whitecircle/HFJOBS-RUNBOOK.md." >&2
  exit 1
fi
export WC_MODE="${WC_MODE:-}"

# 1) Stage config, policies and the pacer patch into the bucket (HF Jobs -v does not upload local dirs).
echo "== staging configs into ${BUCKET_URI}/configs/${RUN_ID}/ =="
hf buckets cp "./tiro/hf-jobs-fallback/${CONFIG}" "${BUCKET_URI}/configs/${RUN_ID}/${CONFIG}"
hf buckets cp "./examples/grpo/online/whitecircle/policies.json" "${BUCKET_URI}/configs/${RUN_ID}/policies.json"
hf buckets cp "./tiro/patches/whitecircle.py" "${BUCKET_URI}/configs/${RUN_ID}/patches/whitecircle.py"

# 2) Submit vLLM and capture its id.
echo "== vLLM job =="
VLLM_JSON="$(bash "${SCRIPT_DIR}/vllm-fallback.sh")"
echo "${VLLM_JSON}"
VLLM_JOB_ID="$(printf '%s' "${VLLM_JSON}" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('id') or d.get('job_id') or '')" 2>/dev/null || true)"
RECORD_DIR="${RECORD_DIR:-${SCRIPT_DIR}/../../run-records}"
mkdir -p "${RECORD_DIR}"
RECORD="${RECORD_DIR}/${RUN_ID}.txt"
if [ -z "${VLLM_JOB_ID}" ]; then
  {
    echo "RUN_ID=${RUN_ID}"
    echo "VLLM_JOB_ID=UNPARSED — resolve with: hf jobs ls (name halo-vllm-${RUN_ID})"
  } > "${RECORD}"
  echo "FAIL: could not parse the vLLM job id. The job may be live and billing under the name halo-vllm-${RUN_ID}; resolve it with 'hf jobs ls' and cancel with 'hf jobs cancel <id>'. Trainer NOT submitted. Record: ${RECORD}" >&2
  exit 1
fi
{
  echo "RUN_ID=${RUN_ID}"
  echo "LINE=fallback (HALO-FALLBACK-1) qwen3-4b online GRPO gsm8k; flavors h200 + h200 = \$10/hr"
  echo "VLLM_JOB_ID=${VLLM_JOB_ID}"
  echo "cancel vllm: hf jobs cancel ${NAMESPACE:+--namespace ${NAMESPACE} }${VLLM_JOB_ID}"
} > "${RECORD}"

# 3) Readiness gate: up to 15 min (8 GB model vs the 35B's 70 GB). On failure, cancel vLLM; trainer never bills.
echo "== waiting for vLLM readiness (15 min cap) =="
READY=0
DEADLINE=$(( $(date +%s) + 900 ))
while [ "$(date +%s)" -lt "${DEADLINE}" ]; do
  if hf jobs logs "${NS_ARGS[@]}" "${VLLM_JOB_ID}" 2>/dev/null | grep -q "Application startup complete"; then READY=1; break; fi
  STAGE="$(hf jobs inspect "${NS_ARGS[@]}" "${VLLM_JOB_ID}" --format json 2>/dev/null | python3 -c 'import json,sys
try:
    d = json.load(sys.stdin)
    j = d[0] if isinstance(d, list) else d
    print((j.get("status") or {}).get("stage", ""))
except Exception:
    print("")' || true)"
  case "${STAGE}" in
    COMPLETED|ERROR|CANCELED|CANCELLED|DELETED) echo "vLLM job reached ${STAGE} before readiness" >&2; break ;;
  esac
  sleep 30
done
if [ "${READY}" != "1" ]; then
  echo "FAIL: vLLM not ready in 15 min; cancelling ${VLLM_JOB_ID}. Trainer NOT submitted." >&2
  hf jobs cancel "${NS_ARGS[@]}" "${VLLM_JOB_ID}" || true
  exit 1
fi
echo "vLLM is up."

# 4) Submit the trainer; on submit error, cancel vLLM.
echo "== trainer job =="
if ! TRAINER_JSON="$(bash "${SCRIPT_DIR}/trainer-fallback.sh")"; then
  echo "FAIL: trainer submission errored; cancelling vLLM ${VLLM_JOB_ID}." >&2
  hf jobs cancel "${NS_ARGS[@]}" "${VLLM_JOB_ID}" || true
  exit 1
fi
echo "${TRAINER_JSON}"
TRAINER_JOB_ID="$(printf '%s' "${TRAINER_JSON}" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('id') or d.get('job_id') or '')" 2>/dev/null || true)"
{
  echo "TRAINER_JOB_ID=${TRAINER_JOB_ID:-UNPARSED}"
  echo "cancel trainer: hf jobs cancel ${NAMESPACE:+--namespace ${NAMESPACE} }${TRAINER_JOB_ID:-<trainer-id>}"
} >> "${RECORD}"

# 5) Reaper: the environmental run's reaper, unchanged (same 3-arg interface as launch_small.sh).
if [ -n "${TRAINER_JOB_ID}" ]; then
  nohup bash "${SCRIPT_DIR}/../hf-jobs/reaper.sh" "${VLLM_JOB_ID}" "${TRAINER_JOB_ID}" "${RECORD}" >/dev/null 2>&1 &
  echo "Reaper started (pid $!): it cancels the vLLM job when the trainer finishes."
else
  echo "WARNING: trainer job id unparsed; the reaper was NOT started. Cancel the vLLM job manually when the trainer ends." >&2
fi

echo
echo "Both jobs submitted. Run record: ${RECORD}"
echo "Watch with: hf jobs ls"
echo "Stop thresholds (README; 8 completions/step): cancel BOTH jobs if step-1 weight sync hangs > 10 min, whitecircle/conduct/scored < 0.80 on any step, or < 1.0 on 2 consecutive steps."
echo "Teardown (hf jobs cancel takes ONE id per call):"
echo "  hf jobs cancel ${NAMESPACE:+--namespace ${NAMESPACE} }${VLLM_JOB_ID}"
echo "  hf jobs cancel ${NAMESPACE:+--namespace ${NAMESPACE} }${TRAINER_JOB_ID:-<trainer-id>}"
echo "Then 'hf jobs ls' must show none running."
