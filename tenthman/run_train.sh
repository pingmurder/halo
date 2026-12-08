#!/bin/bash
# Tenth Man v1, HF Job 1: LoRA SFT on one H200 (HALO-TENTHMAN-HFPORT-1). Port of ../tenthman-baseten/run.sh.
# Started inside the job by launch.sh's command from the staged package at /outputs/tenthman/$RUN_ID/pkg/.
# HF Jobs adaptations (the only ones): no BT_* variables, so train.py gets --output-dir (the bucket mount) and
# --work-dir (local disk) explicitly; the package is copied to local disk and md5-checked before anything runs;
# start/end stamps go to the bucket so the merge launcher can enforce the 3 GPU-hour ceiling across both jobs.
# No pip install: the Halo 1.3.0 image pins every dependency (same check as run.sh).
set -euo pipefail
: "${RUN_ID:?RUN_ID not set on the job}"
RUN_DIR="/outputs/tenthman/${RUN_ID}"
PKG=/tmp/tenthman-pkg
ADAPTER_DIR="${RUN_DIR}/adapter"
TIMES="${RUN_DIR}/job1_times.json"

[ -d /outputs ] && [ -w /outputs ] || { echo "FATAL: bucket not mounted read-write at /outputs" >&2; exit 1; }
# First successful train wins: never overwrite a completed adapter (train.py sets overwrite_output_dir).
# Checked before the stamp below, so a refused rerun cannot clobber the completed run's job1_times.json.
if [ -d "${ADAPTER_DIR}" ] && [ -n "$(find "${ADAPTER_DIR}" -name adapter_config.json -print -quit)" ]; then
  echo "FATAL: ${ADAPTER_DIR} already holds an adapter; use a new RUN_ID" >&2; exit 1
fi
START=$(date -u +%s)
echo "{\"start\": ${START}}" > "${TIMES}"
trap 'rc=$?; echo "{\"start\": ${START}, \"end\": $(date -u +%s), \"rc\": ${rc}}" > "${TIMES}" || true' EXIT

rm -rf "${PKG}"; mkdir -p "${PKG}"
cp -r "${RUN_DIR}/pkg/." "${PKG}/"
(cd "${PKG}" && md5sum -c --quiet pkg.md5) || { echo "FATAL: staged package fails its md5 manifest" >&2; exit 1; }
cd "${PKG}"
# HF cache on the job's local ephemeral disk (trainer-small.sh's ruling, superseding the runbook's /outputs/hf):
# 20.2 GB download per job, no bucket write races.
export HF_HOME=/tmp/hf-home PYTHONDONTWRITEBYTECODE=1
echo "[run] run=${RUN_ID} adapter=${ADAPTER_DIR} cache=${HF_HOME}"
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h /tmp /outputs
python - <<'PY'
import trl, peft, transformers, torch
want = {"transformers": "5.24.1", "trl": "1.14.2", "peft": "0.22.0"}
got = {"transformers": transformers.__version__, "trl": trl.__version__, "peft": peft.__version__}
assert got == want, f"image pins moved: {got} != {want}"
import transformers.models.inkling2_loop  # noqa: F401  (Inkling-2-Mini support)
assert torch.cuda.is_available(), "no GPU visible"
print("[run] deps OK", got, torch.__version__, torch.cuda.get_device_name(0))
PY
: "${HF_TOKEN:?HF_TOKEN secret not injected}"
mkdir -p "${ADAPTER_DIR}"
# Stop rule backstop: the job ends itself before 3 GPU-hours even if nobody is watching. train.py execs Halo's
# sft.py (audit F2), so timeout's TERM and the --kill-after SIGKILL reach the trainer directly.
timeout --signal=TERM --kill-after=120 "${TENTHMAN_MAX_SECONDS:-9900}" \
    python -u train.py --output-dir "${ADAPTER_DIR}" --work-dir /tmp/tenthman-work
echo "[run] done; checkpoints:"; ls -la "${ADAPTER_DIR}"
