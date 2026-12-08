#!/usr/bin/env bash
# vLLM rollout server job — HALO-FALLBACK-1 small run (Qwen3-4B online GRPO on GSM8K).
# Online GRPO generates on a SEPARATE vLLM server (human-docs/training-methods/online-grpo.md:9-10);
# on HF Jobs that is a second job in the trainer's network group (human-docs/huggingface-jobs.md:304-348).
# Run via launch_fallback.sh (submits this first), or directly:
#   DRY_RUN=1 bash vllm-fallback.sh   # prints the job spec, submits nothing
# Paid submits print the job JSON on stdout (the launcher parses the id).
set -euo pipefail

RUN_ID="${RUN_ID:-halo-fb-$(date -u +%Y%m%d-%H%M%S)}"
GROUP="${GROUP:-halo-grpo-fallback}"           # network group; lowercase alnum/dash, <=46 chars
VLLM_TIMEOUT="${VLLM_TIMEOUT:-60m}"            # outlives the trainer's 45m
BUCKET_URI="${BUCKET_URI:-hf://buckets/AIArch242/halo-runs}"
NS_ARGS=()
[ -n "${NAMESPACE:-}" ] && NS_ARGS=(--namespace "${NAMESPACE}")
: "${HF_TOKEN:?HF_TOKEN missing — the model download is authenticated}"

VLLM_IMAGE="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
DRY=()
JSON=()
if [ "${DRY_RUN:-0}" = "1" ]; then DRY=(--dry-run); else JSON=(--json); fi

# Flags = Halo's own HF Jobs online-GRPO server for this exact model (huggingface-jobs.md:322-329):
# NCCL weight transfer, token ids, processed_logprobs (Halo's preflight refuses raw; HALO-VLLM-FIX-1),
# prefix caching. Qwen3-4B-Instruct-2507 is non-thinking: no --reasoning-parser; dense: no --moe-backend.
# No --api-key, never --expose. cd /tmp: never start from a dir holding a halo/ checkout.
hf jobs run \
  --name "halo-vllm-${RUN_ID}" \
  --flavor h200 \
  --network-group "${GROUP}" --network-alias vllm \
  --timeout "${VLLM_TIMEOUT}" \
  --detach \
  "${NS_ARGS[@]}" \
  -v "${BUCKET_URI}:/outputs" \
  -e VLLM_SERVER_DEV_MODE=1 \
  -s HF_TOKEN \
  "${DRY[@]}" "${JSON[@]}" \
  "${VLLM_IMAGE}" -- \
  sh -c 'cd /tmp && exec vllm serve Qwen/Qwen3-4B-Instruct-2507 \
    --port 8000 --dtype auto \
    --weight-transfer-config "{\"backend\":\"nccl\"}" \
    --return-tokens-as-token-ids \
    --logprobs-mode processed_logprobs \
    --enable-prefix-caching'
