"""Tenth Man v1, job 2: merge the trained LoRA into Inkling-2-Mini and export a bf16 checkpoint for HF.

Runs as the second Baseten job (config_merge.py), which loads job 1's synced checkpoints into $BT_LOAD_CHECKPOINT_DIR
before this starts. The merge is Halo's scripts/after_training/merge_peft_adapters.py (in-memory, not --streaming):
from_pretrained dequantizes the release's NVFP4/MXFP8 experts to bf16 and drops its modelopt quantization_config, so
the merged save is a plain bf16 checkpoint (agent-docs/models/inkling2.md#inkling-2-mini, "fp32 masters and saves").
A --streaming merge would keep the experts packed, so it is not used.

Publishing is opt-in: nothing leaves the job unless --publish is passed AND both repo ids are given. The default run
merges, verifies and writes the merged checkpoint under $BT_CHECKPOINT_DIR (synced by Baseten) only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tenthman_format as tf  # noqa: E402
from train import BASE_MODEL, BASE_REVISION, V1_DATA, V1_MD5  # noqa: E402

CKPT_RE = re.compile(r"checkpoint-(\d+)$")


def find_adapter(load_dir: Path) -> Path:
    """The final adapter: a dir holding adapter_config.json that is not a checkpoint-N (the trainer's last save),
    else the highest checkpoint-N. Fails loudly when there is none or the final save is ambiguous."""
    dirs = sorted({p.parent for p in load_dir.rglob("adapter_config.json")})
    if not dirs:
        raise SystemExit(f"FATAL: no adapter_config.json under {load_dir}")
    final = [d for d in dirs if not CKPT_RE.search(d.name)]
    if len(final) > 1:
        raise SystemExit(f"FATAL: {len(final)} final adapters under {load_dir}, pass --adapter-dir: {final}")
    if final:
        return final[0]
    return max(dirs, key=lambda d: int(CKPT_RE.search(d.name).group(1)))


def verify_merged(out: Path) -> dict:
    from safetensors import safe_open

    cfg = json.loads((out / "config.json").read_text())
    if "quantization_config" in cfg or "quantization_config" in cfg.get("text_config", {}):
        raise SystemExit("FATAL: merged config.json still declares a quantization_config")
    dtypes, n, lora_keys = Counter(), 0, []
    for f in sorted(out.glob("*.safetensors")):
        with safe_open(str(f), "pt") as fh:
            for k in fh.keys():
                dtypes[str(fh.get_slice(k).get_dtype())] += 1
                n += 1
                if "lora_" in k:
                    lora_keys.append(k)
    if lora_keys:
        raise SystemExit(f"FATAL: merged checkpoint still holds LoRA tensors: {lora_keys[:3]}")
    packed = {d for d in dtypes if d.upper() in ("U8", "F8_E4M3", "F8_E5M2")}
    if packed:
        raise SystemExit(f"FATAL: merged checkpoint holds packed/quantized tensors ({dict(dtypes)})")
    if n == 0:
        raise SystemExit(f"FATAL: no safetensors tensors found under {out}")
    size = sum(f.stat().st_size for f in out.glob("*.safetensors"))
    return {"tensors": n, "dtypes": dict(dtypes), "bytes": size, "architectures": cfg.get("architectures")}


MODEL_CARD = """---
license: apache-2.0
base_model: {base}
datasets:
- {dataset_repo}
tags: [lora-merged, code-review, tenth-man]
---
# Tenth Man v1 (Inkling-2-Mini, LoRA SFT merged)

Audits a coding agent's git diff against the spec it was given: per criterion MET / PARTIAL / MISSING.
Base `{base}` @ `{rev}`; LoRA r16 / alpha 32 on the text tower's attention, merged into bf16.
Trained on `{dataset_repo}` (200 synthetic spec/diff/verdict rows from public-upstream Halo history, Halo License:
Apache-2.0 plus supplemental terms). Prompt format and answer schema: `tenthman_format.py` in this repo.
Effort signal: every training row rendered at `reasoning_effort="high"` (0.9); prompt the model the same way.

Trained with Halo (https://github.com/whitecircle/halo).
"""


DATASET_CARD = """---
license: other
license_name: halo-license
license_link: LICENSE
pretty_name: Tenth Man v1 (spec/diff/verdict SFT rows)
tags: [code-review, synthetic, sft]
---
# Tenth Man v1 SFT rows

200 synthetic rows (100 fully MET, 100 with one known violation) for auditing a coding agent's git diff against its
spec: `{{spec, diff, criteria: [{{criterion, verdict}}], effort, ...}}`, verdicts MET / PARTIAL / MISSING, labelled by
construction (unmutated real diffs, or one known mutation). `data/train.jsonl`, md5 `{md5}`. Trained model:
`{model_repo}`.

## Provenance and license
The diffs and commit messages come from the public-upstream history of **Halo** (whitecircle), which is licensed
under the Halo License (Apache-2.0 plus supplemental terms); this dataset builds on Halo and is distributed under
those same terms. builds_on: Halo (whitecircle). Rows were generated mechanically (no model inference); one
repository was entirely held out for evaluation and contributes zero rows.
"""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--load-dir", default=os.environ.get("BT_LOAD_CHECKPOINT_DIR", "/tmp/loaded_checkpoints"))
    p.add_argument("--adapter-dir", default=None, help="skip discovery and merge this adapter")
    p.add_argument("--output-dir", default=None, help="default: $BT_CHECKPOINT_DIR/tenthman-v1-merged")
    p.add_argument("--halo-root", default=os.environ.get("HALO_ROOT", "/workspace"))
    p.add_argument("--publish", action="store_true", help="upload merged model + dataset to HF (Brian's gate)")
    p.add_argument("--model-repo", default=os.environ.get("TENTHMAN_MODEL_REPO"))
    p.add_argument("--dataset-repo", default=os.environ.get("TENTHMAN_DATASET_REPO"))
    p.add_argument("--public", action="store_true", help="create the HF repos public (the entry requires it; TENTHMAN_PUBLIC=1)")
    a = p.parse_args()

    adapter = Path(a.adapter_dir) if a.adapter_dir else find_adapter(Path(a.load_dir))
    acfg = json.loads((adapter / "adapter_config.json").read_text())
    print(f"[merge] adapter {adapter}: base={acfg.get('base_model_name_or_path')} r={acfg.get('r')} "
          f"targets={acfg.get('target_modules')}", flush=True)
    base = str(acfg.get("base_model_name_or_path") or "")
    # The hub id, or a local snapshot path of it (models--thinkingmachines--Inkling-2-Mini/...) if a loader recorded one
    if base != BASE_MODEL and "Inkling-2-Mini" not in base:
        raise SystemExit(f"FATAL: adapter base {base!r} is not {BASE_MODEL!r}")
    if base != BASE_MODEL:
        print(f"[merge] WARNING: adapter records base {base!r}; merging against {BASE_MODEL}@{BASE_REVISION}")

    ckpt_root = os.environ.get("BT_CHECKPOINT_DIR")
    if a.output_dir is None and ckpt_root is None:
        raise SystemExit("FATAL: BT_CHECKPOINT_DIR unset and no --output-dir")
    out = Path(a.output_dir or Path(ckpt_root) / "tenthman-v1-merged")
    cmd = [sys.executable, str(Path(a.halo_root) / "scripts/after_training/merge_peft_adapters.py"),
           "--adapter_dir", str(adapter), "--output_dir", str(out), "--dtype", "bfloat16",
           "--base_revision", BASE_REVISION, "--device_map", "auto"]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [a.halo_root, os.environ.get("PYTHONPATH")])))
    print(f"[merge] {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, cwd=a.halo_root, env=env)
    signal.signal(signal.SIGTERM, lambda *_: proc.terminate())
    rc = proc.wait()
    if rc:
        return rc

    report = verify_merged(out)
    print(f"[merge] verified: {json.dumps(report)}", flush=True)
    for name in ("tenthman_format.py", "eval_heldout.py"):
        shutil.copy2(HERE / name, out / name)
    (out / "README.md").write_text(MODEL_CARD.format(base=BASE_MODEL, rev=BASE_REVISION,
                                                     dataset_repo=a.dataset_repo or "<dataset repo>"))
    (out / "tenthman_merge_report.json").write_text(json.dumps({"adapter": str(adapter), **report}, indent=1))

    if not a.publish:
        print("[merge] --publish not set: nothing uploaded. Merged checkpoint stays in the synced checkpoint dir.")
        return 0
    if not (a.model_repo and a.dataset_repo):
        raise SystemExit("FATAL: --publish needs --model-repo and --dataset-repo")
    if tf.md5_file(V1_DATA) != V1_MD5:
        raise SystemExit("FATAL: dataset md5 drifted; refusing to publish")
    license_files = [Path(a.halo_root) / n for n in ("LICENSE", "APACHE-2.0.txt")]  # Halo License s.5: ship it whole
    missing = [str(f) for f in license_files if not f.is_file()]
    if missing:
        raise SystemExit(f"FATAL: Halo license files missing, refusing to publish: {missing}")
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    for repo, kind in ((a.dataset_repo, "dataset"), (a.model_repo, "model")):
        api.create_repo(repo, repo_type=kind, private=not a.public, exist_ok=True)
    api.upload_file(path_or_fileobj=DATASET_CARD.format(model_repo=a.model_repo, md5=V1_MD5).encode(),
                    path_in_repo="README.md", repo_id=a.dataset_repo, repo_type="dataset",
                    commit_message="Dataset card: Halo License attribution, provenance, schema")
    api.upload_file(path_or_fileobj=str(V1_DATA), path_in_repo="data/train.jsonl", repo_id=a.dataset_repo,
                    repo_type="dataset", commit_message="Tenth Man v1 SFT rows (sample_v1, md5 " + V1_MD5 + ")")
    for f in license_files:
        api.upload_file(path_or_fileobj=str(f), path_in_repo=f.name, repo_id=a.dataset_repo, repo_type="dataset",
                        commit_message=f"Halo License (Section 5): {f.name}")
    api.upload_folder(folder_path=str(out), repo_id=a.model_repo, repo_type="model",
                      commit_message="Tenth Man v1: Inkling-2-Mini + LoRA r16 merged, bf16")
    print(f"[merge] published model {a.model_repo} and dataset {a.dataset_repo} (public={a.public})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
