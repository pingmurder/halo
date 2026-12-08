#!/bin/bash
# Tenth Man v1, HF Job 2: merge job 1's LoRA into Inkling-2-Mini and export bf16 to the bucket (HALO-TENTHMAN-HFPORT-1).
# HF Jobs counterpart of the Baseten merge job: job 1's adapter is read straight from the bucket mount (no
# BT_LOAD_CHECKPOINT_DIR), the merged checkpoint goes to /outputs/tenthman/$RUN_ID/merged. merge_export.py is run
# WITHOUT --publish, so nothing leaves the bucket; publishing stays gated on Brian's publish GO (separate step).
set -euo pipefail
: "${RUN_ID:?RUN_ID not set on the job}"
RUN_DIR="/outputs/tenthman/${RUN_ID}"
PKG=/tmp/tenthman-pkg
ADAPTER_DIR="${RUN_DIR}/adapter"
MERGED_DIR="${RUN_DIR}/merged"
TIMES="${RUN_DIR}/job2_times.json"

[ -d /outputs ] && [ -w /outputs ] || { echo "FATAL: bucket not mounted read-write at /outputs" >&2; exit 1; }
# Port-audit F4: checked before the stamp below, so a refused rerun cannot clobber a completed job2_times.json.
if [ -d "${MERGED_DIR}" ] && [ -n "$(ls -A "${MERGED_DIR}")" ]; then
  echo "FATAL: ${MERGED_DIR} is not empty; a merge already ran for this RUN_ID" >&2; exit 1
fi
START=$(date -u +%s)
echo "{\"start\": ${START}}" > "${TIMES}"
trap 'rc=$?; echo "{\"start\": ${START}, \"end\": $(date -u +%s), \"rc\": ${rc}}" > "${TIMES}" || true' EXIT

rm -rf "${PKG}"; mkdir -p "${PKG}"
cp -r "${RUN_DIR}/pkg/." "${PKG}/"
(cd "${PKG}" && md5sum -c --quiet pkg.md5) || { echo "FATAL: staged package fails its md5 manifest" >&2; exit 1; }
cd "${PKG}"
export HF_HOME=/tmp/hf-home PYTHONDONTWRITEBYTECODE=1
echo "[merge-run] run=${RUN_ID} adapter=${ADAPTER_DIR} merged=${MERGED_DIR}"
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h /tmp /outputs
python - <<'PY'
import trl, peft, transformers, torch
want = {"transformers": "5.24.1", "trl": "1.14.2", "peft": "0.22.0"}
got = {"transformers": transformers.__version__, "trl": trl.__version__, "peft": peft.__version__}
assert got == want, f"image pins moved: {got} != {want}"
import transformers.models.inkling2_loop  # noqa: F401
assert torch.cuda.is_available(), "no GPU visible"
print("[merge-run] deps OK", got, torch.__version__, torch.cuda.get_device_name(0))
PY
: "${HF_TOKEN:?HF_TOKEN secret not injected}"
# Any adapter under adapter/: merge_export.py's audited find_adapter picks the top-level final save, else the
# highest checkpoint-N (whether Halo's sft.py writes a top-level final save is not verified at $0).
[ -n "$(find "${ADAPTER_DIR}" -name adapter_config.json -print -quit 2>/dev/null)" ] \
  || { echo "FATAL: no adapter_config.json under ${ADAPTER_DIR} (job 1 incomplete?)" >&2; exit 1; }
# In-job backstop set by the launcher from the 3 GPU-hour budget left after job 1 (5 min inside the HF timeout).
# merge_export.py forwards TERM to Halo's merge_peft_adapters.py (audit F2), so --kill-after still fires.
timeout --signal=TERM --kill-after=120 "${TENTHMAN_MAX_SECONDS:?launcher sets TENTHMAN_MAX_SECONDS}" \
    python -u merge_export.py --load-dir "${ADAPTER_DIR}" --output-dir "${MERGED_DIR}"
# Port-audit F2: flush the bucket mount, then check the 53 GB write is complete (merge_export.py stays byte-identical).
sync
python - "${MERGED_DIR}" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
rep = json.loads((out / "tenthman_merge_report.json").read_text())
idx_path = out / "model.safetensors.index.json"
if idx_path.is_file():
    shards = sorted(set(json.loads(idx_path.read_text())["weight_map"].values()))
    missing = [s for s in shards if not (out / s).is_file() or (out / s).stat().st_size == 0]
    assert not missing, f"missing/empty shards in index: {missing}"
total = sum(p.stat().st_size for p in out.glob("*.safetensors"))
assert total >= 48 * 1024**3, f"merged safetensors total too small: {total} bytes (expected ~52.8 GB)"
assert rep.get("bytes") == total, f"report bytes {rep.get('bytes')} != disk {total}"
print(f"[merge-run] post-sync check OK: {len(list(out.glob('*.safetensors')))} shards, {total / 1024**3:.2f} GiB")
PY
echo "[merge-run] done:"; ls -la "${MERGED_DIR}"
