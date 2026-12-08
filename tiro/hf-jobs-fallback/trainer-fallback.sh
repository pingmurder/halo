#!/usr/bin/env bash
# Online GRPO trainer job — HALO-FALLBACK-1 small run (Qwen3-4B-Instruct-2507, GSM8K, conduct term).
# ONE process on ONE H200: `halo launch grpo/online` with no -n runs plain Python, no torchrun, and the
# online path has no Ray layer (the attempt-5/6 failure surface is absent). Qwen3-4B needs one trainer
# GPU (human-docs/cookbooks/halo-whitecircle-cookbook.md:18, :131-133).
# Run via launch_fallback.sh (submits after the vLLM readiness gate), or directly:
#   DRY_RUN=1 bash trainer-fallback.sh   # submits nothing
# Requires WHITECIRCLE_API_KEY and HF_TOKEN in the environment (never printed).
# Paid submits print the job JSON on stdout (the launcher parses the id).
set -euo pipefail

RUN_ID="${RUN_ID:-halo-fb-$(date -u +%Y%m%d-%H%M%S)}"
GROUP="${GROUP:-halo-grpo-fallback}"               # same group as the vLLM job
TRAINER_TIMEOUT="${TRAINER_TIMEOUT:-45m}"          # 4 steps of 8 completions; startup dominates
MAX_STEPS="${MAX_STEPS:-4}"
WARMUP_STEPS="${WARMUP_STEPS:-2}"
SAVE_STEPS="${SAVE_STEPS:-${MAX_STEPS}}"           # small run: save at end
CONFIG="${CONFIG:-qwen3-4b-gsm8k-wc.yaml}"
BUCKET_URI="${BUCKET_URI:-hf://buckets/AIArch242/halo-runs}"
NS_ARGS=()
[ -n "${NAMESPACE:-}" ] && NS_ARGS=(--namespace "${NAMESPACE}")
FIRST_RUN_SSH="${FIRST_RUN_SSH---ssh}"            # FIRST_RUN_SSH="" disables it
SSH_ARGS=()
[ -n "${FIRST_RUN_SSH}" ] && SSH_ARGS=("${FIRST_RUN_SSH}")
DRY=()
JSON=()
if [ "${DRY_RUN:-0}" = "1" ]; then DRY=(--dry-run); else JSON=(--json); fi

# Tier gate (same rule as the environmental run): WC_TIER=50 or WC_MODE=pacer, no default.
if [ "${DRY_RUN:-0}" != "1" ] && [ "${CONFIG}" != "qwen3-4b-gsm8k-ablation.yaml" ] && [ "${WC_TIER:-}" != "50" ] && [ "${WC_MODE:-}" != "pacer" ]; then
  echo "FAIL CLOSED: neither WC_TIER=50 nor WC_MODE=pacer. The conduct-scored run needs the confirmed 50/sec tier or the pacer patch at the 5/sec promo tier. See whitecircle/HFJOBS-RUNBOOK.md." >&2
  exit 1
fi
: "${WHITECIRCLE_API_KEY:?missing — source it from the project .env}"
: "${HF_TOKEN:?missing — source it from the project .env}"

# Carried over from trainer-small.sh unchanged: bucket-staged config with test -f, pacer patch copy +
# live-import assertion (file backend), deadline-bounded /health gate, DIST_NCCL_TIMEOUT_MINUTES=60
# (Halo's NCCL timeout, halo/env.py:118), eval off, seed 42, wandb off, --key=value overrides only.
# Dropped, with reason: the tilelang install -- the fla guard it works around raises only in gated
# chunk_bwd_dqkwg (fla/ops/common/chunk_o.py:727, `g is not None`), reached only by gated-delta-rule
# layers (Qwen3.6); dense Qwen3-4B has none. The Ray head and --ray_address / --rollout_server_url
# (environmental-only; online uses --vllm_server_host/port). The pacer's file backend is host-local
# flock state, correct for one process in one container.
hf jobs run \
  --name "halo-trainer-${RUN_ID}" \
  --flavor h200 \
  --network-group "${GROUP}" \
  --timeout "${TRAINER_TIMEOUT}" \
  "${SSH_ARGS[@]}" \
  --detach \
  "${NS_ARGS[@]}" \
  -v "${BUCKET_URI}:/outputs" \
  -e DIST_NCCL_TIMEOUT_MINUTES=60 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e WANDB_MODE=disabled \
  -e WC_MODE="${WC_MODE:-}" \
  -e HALO_WC_PACE_RATE="${HALO_WC_PACE_RATE:-4}" \
  -e HALO_WC_PACE_BACKEND="${HALO_WC_PACE_BACKEND:-file}" \
  -e HALO_WC_MAX_EVENTS_PER_REQUEST="${HALO_WC_MAX_EVENTS_PER_REQUEST:-5}" \
  -e HALO_WC_RATELIMIT_RETRIES="${HALO_WC_RATELIMIT_RETRIES:-3}" \
  -s WHITECIRCLE_API_KEY -s HF_TOKEN \
  "${DRY[@]}" "${JSON[@]}" \
  "public.ecr.aws/whitecircle/halo:hopper-1.3.0" -- \
  sh -c 'set -e; CFG=/outputs/configs/'"${RUN_ID}"'/'"${CONFIG}"'; \
    if [ ! -f "$CFG" ]; then echo "FATAL: config $CFG not found in bucket (launch_fallback.sh stages it before submit)" >&2; exit 1; fi; \
    if [ "${WC_MODE:-}" = "pacer" ]; then \
      PATCH=/outputs/configs/'"${RUN_ID}"'/patches/whitecircle.py; \
      SCORER=$(python3 -c "import halo.rewards.scorers.whitecircle as m; print(m.__file__)"); \
      if [ ! -f "$PATCH" ]; then echo "FATAL: WC_MODE=pacer but $PATCH not staged" >&2; exit 1; fi; \
      cp "$PATCH" "$SCORER" || { echo "FATAL: could not copy pacer patch over $SCORER" >&2; exit 1; }; \
      rm -f "$(dirname "$SCORER")"/__pycache__/whitecircle*.pyc; \
      python3 -c "import halo.rewards.scorers.whitecircle as m; assert m._PACE_RATE > 0 and m._MAX_EVENTS_PER_REQUEST_PACED <= 5 and m._PACE_BACKEND == \"file\", (m._PACE_RATE, m._MAX_EVENTS_PER_REQUEST_PACED, m._PACE_BACKEND)" || { echo "FATAL: patched scorer import check failed (pace rate / chunk cap / backend not live)" >&2; exit 1; }; \
      echo "pacer patch applied and import-verified: $PATCH -> $SCORER (backend ${HALO_WC_PACE_BACKEND:-file}, rate ${HALO_WC_PACE_RATE:-4} events/sec)"; \
    fi; \
    ready=0; deadline=$(( $(date +%s) + 300 )); i=0; \
    while [ "$(date +%s)" -lt "$deadline" ]; do \
      i=$((i+1)); \
      code=$(curl -s -o /dev/null -w "%{http_code}" -m 5 "http://${HF_NETWORK_GROUP_PREFIX}vllm:8000/health" 2>/dev/null || true); \
      echo "vllm health probe $i: $code"; \
      if [ "$code" = "200" ]; then ready=1; break; fi; \
      sleep 20; \
    done; \
    if [ "$ready" != "1" ]; then echo "FATAL: vLLM not healthy within 5 min — aborting before halo launch" >&2; exit 1; fi; \
    exec halo launch grpo/online "$CFG" \
    --vllm_server_host="${HF_NETWORK_GROUP_PREFIX}vllm" \
    --vllm_server_port=8000 \
    --max_steps='"${MAX_STEPS}"' --warmup_steps='"${WARMUP_STEPS}"' \
    --eval_strategy=no --seed=42 \
    --save_strategy=steps --save_steps='"${SAVE_STEPS}"' \
    --output_dir=/outputs/'"${RUN_ID}"
