#!/usr/bin/env bash
# Tenth Man v1 on HF Jobs (HALO-TENTHMAN-HFPORT-1): job 1 trains the LoRA, job 2 merges it to bf16 in the bucket.
#
#   DRY_RUN=1 bash launch.sh            zero-spend: local checks + BOTH job specs via `hf jobs run --dry-run`;
#                                       prints the staging commands, writes nothing anywhere, submits nothing
#   bash launch.sh train                stage the package to the bucket, submit job 1, write the run record
#   RUN_ID=<id> bash launch.sh merge    job 1 must be COMPLETED (JSON stage) with a clean exit stamp; submits job 2
#                                       with an HF timeout sized to what is left of the 3 GPU-hour ceiling
#   RUN_ID=<id> bash launch.sh status   JSON stage of both jobs
#
# Paid modes only after Neon's audit of this port and Brian's GO. Secrets come from the repo-root .env (or the
# environment) and are never printed (hf masks -s values; the dry run uses a placeholder if HF_TOKEN is unset).
# Every hf status/id read is `--json` parsed by hfjobs_json.py: no table greps (fallback-audit F1).
set -euo pipefail

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "${PKG_DIR}" rev-parse --show-toplevel 2>/dev/null || echo "${PKG_DIR}/../..")"
MODE="${1:-}"
DRY_RUN="${DRY_RUN:-0}"
[ "${DRY_RUN}" = "1" ] && MODE="dry"
case "${MODE}" in dry|train|merge|status) ;; *) echo "usage: DRY_RUN=1 bash launch.sh | bash launch.sh train|merge|status" >&2; exit 2;; esac

if [ -n "${HF_VENV_BIN:-}" ] && [ -d "${HF_VENV_BIN}" ]; then export PATH="${HF_VENV_BIN}:$PATH"; fi
command -v hf >/dev/null || { echo "FAIL: hf CLI not on PATH" >&2; exit 1; }
export PYTHONDONTWRITEBYTECODE=1
J() { python3 "${PKG_DIR}/hfjobs_json.py" "$@"; }

IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BUCKET_URI="${BUCKET_URI:-hf://buckets/AIArch242/halo-runs}"
NAMESPACE="${NAMESPACE:-}"
set_ns_args() { NS_ARGS=(); [ -n "${NAMESPACE}" ] && NS_ARGS=(--namespace "${NAMESPACE}"); return 0; }
set_ns_args
TRAIN_TIMEOUT="${TRAIN_TIMEOUT:-170m}"              # HF-side cap: the 2h45m in-job backstop + 5 min
TRAIN_MAX_SECONDS="${TENTHMAN_MAX_SECONDS:-9900}"   # in-job backstop, as run.sh
GPU_CEILING_MIN="${GPU_CEILING_MIN:-180}"           # stop rule: 3 GPU-hours across BOTH jobs
MERGE_CAP_MIN="${MERGE_CAP_MIN:-90}"                # job 2's own cap, as the Baseten merge job (1h30m)
MERGE_FLOOR_MIN="${MERGE_FLOOR_MIN:-30}"            # below this, job 2 is not worth submitting
# Port-audit F3: an override must stay inside the GPU ceiling and leave >=180s between the in-job backstop and HF's cap.
python3 - "${TRAIN_TIMEOUT}" "${TRAIN_MAX_SECONDS}" "${GPU_CEILING_MIN}" <<'PY'
import re, sys
raw, max_s, ceil_m = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = re.fullmatch(r"(\d+)([smhd]?)", raw)
if not m:
    sys.exit(f"FAIL: invalid TRAIN_TIMEOUT={raw!r}")
mult = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]
t_sec = int(m.group(1)) * mult
if t_sec <= 0 or t_sec > ceil_m * 60:
    sys.exit(f"FAIL: TRAIN_TIMEOUT={raw} ({t_sec}s) exceeds GPU_CEILING_MIN={ceil_m}m")
if max_s <= 0 or max_s + 180 > t_sec:
    sys.exit(f"FAIL: TENTHMAN_MAX_SECONDS={max_s}s must leave >=180s inside TRAIN_TIMEOUT={raw} ({t_sec}s)")
PY
RECORD_DIR="${RECORD_DIR:-${REPO_ROOT}/run-records}"

# Reused files must be byte-identical to the audited tenthman-baseten package (afda208d); md5s from HALO-TENTHMAN-HFPORT-1.
PINS="a9ada864bfb42b0288370372714b9ce7  train.py
53e47a458b2893b72c7e20c3e71f6fa5  tenthman_format.py
9f64350755c4a3d5d2635f1d588645f4  merge_export.py
9dbe9dd76835831562cadbc528616f35  eval_heldout.py
0e75a65072ccd4db554f293f301a2101  data/sample_v1.jsonl"
STAGED=(train.py tenthman_format.py merge_export.py eval_heldout.py data/sample_v1.jsonl run_train.sh run_merge.sh)

local_checks() {
  (cd "${PKG_DIR}" && printf '%s\n' "${PINS}" | md5sum -c --quiet -) \
    || { echo "FAIL: a reused file drifted from the audited afda208d copy" >&2; exit 1; }
  (cd "${PKG_DIR}" && python3 train.py --validate-only) >/dev/null \
    || { echo "FAIL: train.py --validate-only (200 v1 rows) failed locally" >&2; exit 1; }
  J selftest >/dev/null || { echo "FAIL: hfjobs_json selftest" >&2; exit 1; }
  echo "local checks OK: reused files match afda208d md5s, 200/200 rows validate, JSON parser selftest passes"
}

# job_spec <train|merge> <hf-timeout> <in-job-seconds> <extra hf args...>: one `hf jobs run`; stdout = hf's output.
job_spec() {
  local kind="$1" timeout="$2" maxsec="$3"; shift 3
  hf jobs run \
    --name "tenthman-${kind}-${RUN_ID}" \
    --label "tenthman_run=${RUN_ID}" \
    --flavor h200 \
    --timeout "${timeout}" \
    "${NS_ARGS[@]}" \
    -v "${BUCKET_URI}:/outputs" \
    -e RUN_ID="${RUN_ID}" \
    -e TENTHMAN_MAX_SECONDS="${maxsec}" \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -s HF_TOKEN \
    "$@" \
    "${IMAGE}" -- \
    bash -c 'S=/outputs/tenthman/${RUN_ID}/pkg/run_'"${kind}"'.sh; if [ ! -f "$S" ]; then echo "FATAL: $S not staged (launch.sh train stages it before submit)" >&2; exit 1; fi; exec bash "$S"'
}

stage_cmds() {  # prints (dry) or runs (paid) the bucket staging
  local f
  for f in "${STAGED[@]}" pkg.md5; do
    local src="${PKG_DIR}/${f}"; [ "${f}" = pkg.md5 ] && src="${MD5_FILE:-}"
    if [ "${MODE}" = "dry" ]; then echo "  hf buckets cp ${f} ${BUCKET_URI}/tenthman/${RUN_ID}/pkg/${f}"
    else hf buckets cp "${src}" "${BUCKET_URI}/tenthman/${RUN_ID}/pkg/${f}" >/dev/null; fi
  done
}

record_get() { sed -n "s/^$1=//p" "${RECORD}" | tail -1; }
check_run_id() {  # port-audit F5: RUN_ID is expanded inside the remote bash -c path and the record filename
  case "${RUN_ID}" in ""|*[!A-Za-z0-9._-]*) echo "FAIL: invalid RUN_ID=${RUN_ID}" >&2; exit 2;; esac
}

submit() {  # submit <kind> <timeout> <maxsec>: prints the job id, or exits after recording UNPARSED
  local kind="$1" out id
  out="$(job_spec "$@" --detach --json)" || { echo "FAIL: ${kind} submission errored (hf output above)" >&2; exit 1; }
  if ! id="$(printf '%s' "${out}" | J id 2>/dev/null)"; then
    id="$(hf jobs ps -a --json --name "tenthman-${kind}-${RUN_ID}" "${NS_ARGS[@]}" 2>/dev/null | J id-by-name "tenthman-${kind}-${RUN_ID}" 2>/dev/null || true)"
  fi
  if [ -z "${id}" ]; then
    local ns_hint="${NS_ARGS:+ ${NS_ARGS[*]}}"
    echo "${kind^^}_JOB_ID=UNPARSED (resolve: hf jobs ps -a --json --name tenthman-${kind}-${RUN_ID}${ns_hint})" >> "${RECORD}"
    echo "FAIL: could not parse the ${kind} job id. It may be live and billing as tenthman-${kind}-${RUN_ID}; resolve with 'hf jobs ps -a --json --name tenthman-${kind}-${RUN_ID}${ns_hint}' and cancel with 'hf jobs cancel <id>${ns_hint}'. Record: ${RECORD}" >&2
    exit 1
  fi
  printf '%s' "${id}"
}

if [ "${MODE}" = "dry" ]; then
  RUN_ID="${RUN_ID:-tenthman-v1-dryrun}"
  check_run_id
  local_checks
  [ -n "${HF_TOKEN:-}" ] || export HF_TOKEN="dry-run-placeholder"   # hf masks it; dry runs make no API call
  echo "== staging (paid mode runs these; the dry run does not) =="
  stage_cmds
  echo "== job 1: train (dry run) =="
  job_spec train "${TRAIN_TIMEOUT}" "${TRAIN_MAX_SECONDS}" --dry-run
  echo "== job 2: merge/export (dry run; paid mode sizes the timeout from job 1's actual minutes, cap ${MERGE_CAP_MIN}m) =="
  job_spec merge "${MERGE_CAP_MIN}m" "$(( (MERGE_CAP_MIN - 5) * 60 ))" --dry-run
  echo "Dry-run complete; NO jobs submitted, nothing staged."
  exit 0
fi

ENV_FILE="${ENV_FILE:-${REPO_ROOT}/.env}"
if [ -f "${ENV_FILE}" ]; then set -a; . "${ENV_FILE}"; set +a; fi
set_ns_args   # port-audit F1: .env may set NAMESPACE
export HF_TOKEN
: "${HF_TOKEN:?HF_TOKEN missing (env or ${ENV_FILE})}"

if [ "${MODE}" = "train" ]; then
  RUN_ID="${RUN_ID:-tenthman-v1-$(date -u +%Y%m%d-%H%M%S)}"
  check_run_id
  RECORD="${RECORD_DIR}/${RUN_ID}.txt"
  [ -e "${RECORD}" ] && { echo "FAIL: ${RECORD} exists; RUN_ID ${RUN_ID} already launched" >&2; exit 1; }
  local_checks
  job_spec train "${TRAIN_TIMEOUT}" "${TRAIN_MAX_SECONDS}" --dry-run >/dev/null \
    || { echo "FAIL: job 1 spec does not dry-run clean" >&2; exit 1; }
  MD5_FILE="$(mktemp)"; trap 'rm -f "${MD5_FILE}"' EXIT
  (cd "${PKG_DIR}" && md5sum "${STAGED[@]}") > "${MD5_FILE}"
  echo "== staging package into ${BUCKET_URI}/tenthman/${RUN_ID}/pkg/ =="
  stage_cmds
  mkdir -p "${RECORD_DIR}"
  { echo "RUN_ID=${RUN_ID}"; echo "BUCKET=${BUCKET_URI}/tenthman/${RUN_ID}"; echo "NAMESPACE=${NAMESPACE}"
    echo "TRAIN_SUBMITTED_AT=$(date -u +%FT%TZ)"; } > "${RECORD}"
  echo "== submitting job 1 (train, h200, timeout ${TRAIN_TIMEOUT}) =="
  ID="$(submit train "${TRAIN_TIMEOUT}" "${TRAIN_MAX_SECONDS}")"
  { echo "TRAIN_JOB_ID=${ID}"; echo "cancel train: hf jobs cancel ${ID} ${NS_ARGS[*]}"; } >> "${RECORD}"
  echo "Job 1 submitted: ${ID}. Record: ${RECORD}"
  echo "Watch:  hf jobs logs ${ID} ${NS_ARGS[*]}     Stage: RUN_ID=${RUN_ID} bash ${BASH_SOURCE[0]} status"
  echo "Cancel: hf jobs cancel ${ID} ${NS_ARGS[*]}"
  echo "Next, after job 1 is COMPLETED:  RUN_ID=${RUN_ID} bash ${BASH_SOURCE[0]} merge"
  exit 0
fi

: "${RUN_ID:?RUN_ID required (the job 1 run id)}"
check_run_id
RECORD="${RECORD_DIR}/${RUN_ID}.txt"
[ -f "${RECORD}" ] || { echo "FAIL: no run record ${RECORD}" >&2; exit 1; }
# Port-audit F1: status/merge use the namespace job 1 was submitted under; a conflicting env NAMESPACE refuses.
REC_NS="$(record_get NAMESPACE)"
if [ -n "${NAMESPACE}" ] && [ -n "${REC_NS}" ] && [ "${NAMESPACE}" != "${REC_NS}" ]; then
  echo "FAIL: NAMESPACE=${NAMESPACE} conflicts with record NAMESPACE=${REC_NS} (${RECORD})" >&2; exit 1
fi
[ -z "${NAMESPACE}" ] && NAMESPACE="${REC_NS}"
set_ns_args
TRAIN_ID="$(record_get TRAIN_JOB_ID)"
case "${TRAIN_ID}" in ""|UNPARSED*) echo "FAIL: TRAIN_JOB_ID unresolved in ${RECORD}" >&2; exit 1;; esac

if [ "${MODE}" = "status" ]; then
  for k in TRAIN MERGE; do
    id="$(record_get ${k}_JOB_ID)"; [ -z "${id}" ] && continue
    echo "${k} ${id}: $(hf jobs inspect --json "${id}" "${NS_ARGS[@]}" 2>/dev/null | J stage || echo UNKNOWN)"
  done
  exit 0
fi

# MODE=merge
[ -n "$(record_get MERGE_JOB_ID)" ] && { echo "FAIL: ${RECORD} already has a merge job" >&2; exit 1; }
INSPECT="$(hf jobs inspect --json "${TRAIN_ID}" "${NS_ARGS[@]}")" || { echo "FAIL: hf jobs inspect ${TRAIN_ID}" >&2; exit 1; }
STAGE="$(printf '%s' "${INSPECT}" | J stage)" || { echo "FAIL: could not parse job 1 stage" >&2; exit 1; }
[ "${STAGE}" = "COMPLETED" ] || { echo "FAIL: job 1 ${TRAIN_ID} is ${STAGE}, not COMPLETED; no merge" >&2; exit 1; }
STARTED="$(printf '%s' "${INSPECT}" | J started-at)" || { echo "FAIL: job 1 started_at unparsed" >&2; exit 1; }
TIMES_FILE="$(mktemp)"; trap 'rm -f "${TIMES_FILE}"' EXIT
hf buckets cp "${BUCKET_URI}/tenthman/${RUN_ID}/job1_times.json" "${TIMES_FILE}" >/dev/null 2>&1 || : > "${TIMES_FILE}"
J1=(); [ -n "${JOB1_GPU_MIN:-}" ] && J1=(--job1-min "${JOB1_GPU_MIN}")
BUDGET="$(J merge-budget --started-at "${STARTED}" --times "${TIMES_FILE}" "${J1[@]}" \
  --ceiling-min "${GPU_CEILING_MIN}" --cap-min "${MERGE_CAP_MIN}" --floor-min "${MERGE_FLOOR_MIN}")" \
  || { echo "FAIL CLOSED: 3 GPU-hour budget check refused job 2 (reason above)" >&2; exit 1; }
read -r TMIN TSEC <<<"$(printf '%s' "${BUDGET}" | python3 -c 'import json,sys; b=json.load(sys.stdin); print(b["timeout_min"], b["in_job_seconds"])')"
echo "budget: ${BUDGET}"
job_spec merge "${TMIN}m" "${TSEC}" --dry-run >/dev/null || { echo "FAIL: job 2 spec does not dry-run clean" >&2; exit 1; }
echo "MERGE_SUBMITTED_AT=$(date -u +%FT%TZ) BUDGET=${BUDGET}" >> "${RECORD}"
echo "== submitting job 2 (merge/export, h200, timeout ${TMIN}m) =="
ID="$(submit merge "${TMIN}m" "${TSEC}")"
{ echo "MERGE_JOB_ID=${ID}"; echo "cancel merge: hf jobs cancel ${ID} ${NS_ARGS[*]}"; } >> "${RECORD}"
echo "Job 2 submitted: ${ID}. Merged bf16 checkpoint lands at ${BUCKET_URI}/tenthman/${RUN_ID}/merged/ (not published)."
echo "Cancel: hf jobs cancel ${ID} ${NS_ARGS[*]}"
