"""Tenth Man v1: LoRA SFT of Inkling-2-Mini on the spec/diff/verdict rows, one H200 (HALO-TENTHMAN-BASETEN-1).

The trainer is TRL's SFT as Halo wraps it (scripts/training/sft.py in public.ecr.aws/whitecircle/halo:hopper-1.3.0:
trl 1.14.2, transformers 5.24.1, peft 0.22.0). Stock transformers runs Inkling-2-Mini's attention eager; Halo adds the
inkling2_relative_flex kernel, per-document isolation under packing and the measured one-card LoRA recipe
(examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml, agent-docs/models/inkling2.md#inkling-2-mini). This script:

  1. validates every row of the dataset (tenthman_format.validate_row) and refuses the whole file on any bad row:
     missing/malformed effort, criteria, verdicts, or labels that disagree with the mutation;
  2. checks the dataset's md5 against the pinned v1 sample;
  3. renders each row through Inkling-2-Mini's own chat template with reasoning_effort=row["effort"], measures the
     real token count and fails if any row exceeds --max-length (Halo would silently drop it otherwise);
  4. writes the Halo dataset (messages + effort columns) and the run YAML;
  5. launches Halo's SFT on them (skipped with --prepare-only / --validate-only).

Local, no GPU:  python train.py --validate-only                       (schema check only, stdlib)
                python train.py --prepare-only --tokenizer <dir>      (adds token counts; needs transformers)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import tenthman_format as tf  # noqa: E402

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
BASE_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"  # hub sha checked 2026-12-03 (HEAD 200, ungated, apache-2.0)
V1_DATA = HERE / "data" / "sample_v1.jsonl"
V1_MD5 = "0e75a65072ccd4db554f293f301a2101"
HOLDOUT_REPO = "internal-holdout"  # original value redacted: it names a private repository; tenthman/data/sample_v1.jsonl contains no rows from it (verified at generation), so this filter is a no-op on the shipped data
ASSISTANT_MARKER = "<|message_model|>"  # the template opens every assistant turn with it (completion masking)
EFFORT_LINE = "Thinking effort level: "
LORA_TARGETS = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"


def halo_config(data_dir: Path, output_dir: Path, a: argparse.Namespace) -> dict:
    return {
        # --- model (pinned revision) ---
        "model_name_or_path": BASE_MODEL,
        "model_revision": BASE_REVISION,
        "pad_token": "<|endoftext|>",  # the release names no pad token
        "moe_balancing": "none",  # experts frozen
        "bf16": True,
        # --- LoRA r16 on the text tower's attention (Halo's 1-GPU recipe targets; 7,716,864 params) ---
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "lora_target_modules": LORA_TARGETS,
        # --- data ---
        "dataset": [str(data_dir / "train.jsonl")],  # Halo reads a local dir only as save_to_disk output
        "conversation_field": "messages",
        "reasoning_effort_field": "effort",  # rendered as the template's reasoning_effort, per row ("high" in v1)
        "train_on_completions_only": True,
        "assistant_message_template": ASSISTANT_MARKER,
        "dataset_num_proc": 1,
        # --- sequence ---
        "packing": True,
        "max_length": a.max_length,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": a.grad_accum,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        # --- optimizer ---
        "learning_rate": a.lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": a.warmup_steps,
        "num_train_epochs": float(a.epochs),
        "seed": 1729,
        # --- checkpoints: under $BT_CHECKPOINT_DIR, which Baseten syncs during the run ---
        "output_dir": str(output_dir),
        "overwrite_output_dir": True,
        "save_strategy": "epoch",
        "save_total_limit": a.epochs,
        "eval_strategy": "no",
        "logging_steps": 1,
        "report_to": "none",
    }


def render_and_measure(records: list[dict], tokenizer_path: str, max_length: int) -> dict:
    from transformers import AutoTokenizer  # deferred: --validate-only needs no third-party package

    tok = AutoTokenizer.from_pretrained(tokenizer_path, revision=None if os.path.isdir(tokenizer_path) else BASE_REVISION)
    lengths, over = [], []
    for rec in records:
        text = tok.apply_chat_template(rec["messages"], tokenize=False, reasoning_effort=rec["effort"])
        if text.count(ASSISTANT_MARKER) != 1:
            raise tf.RowSchemaError(f"{rec['row_id']}: rendered text holds {text.count(ASSISTANT_MARKER)} "
                                    f"{ASSISTANT_MARKER!r} markers, expected 1 (completion mask would be wrong)")
        if EFFORT_LINE not in text:
            raise tf.RowSchemaError(f"{rec['row_id']}: rendered text carries no effort line (effort not preserved)")
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        lengths.append(n)
        if n > max_length:
            over.append((rec["row_id"], n))
    if over:
        raise tf.RowSchemaError(f"{len(over)} rows exceed max_length {max_length}: {over[:5]}")
    s = sorted(lengths)
    pick = lambda q: s[min(len(s) - 1, int(q * len(s)))]  # noqa: E731
    return {"rows": len(s), "tokens_total": sum(s), "min": s[0], "p50": pick(0.5), "p90": pick(0.9), "max": s[-1],
            "max_length": max_length}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(V1_DATA))
    p.add_argument("--expected-md5", default=V1_MD5, help="'' disables the pin (only for a new dataset version)")
    p.add_argument("--tokenizer", default=BASE_MODEL, help="hub id or local dir holding the Inkling-2-Mini tokenizer")
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--warmup-steps", type=int, default=3)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--output-dir", default=None, help="default: $BT_CHECKPOINT_DIR")
    p.add_argument("--work-dir", default=None, help="prepared data + YAML; default: $BT_SCRATCH_DIR or /tmp")
    p.add_argument("--halo-root", default=os.environ.get("HALO_ROOT", "/workspace"))
    p.add_argument("--validate-only", action="store_true", help="schema + md5 check, stdlib only")
    p.add_argument("--prepare-only", action="store_true", help="also render/measure and write data + YAML; no train")
    a = p.parse_args()

    if a.expected_md5:
        got = tf.md5_file(a.data)
        if got != a.expected_md5:
            raise SystemExit(f"FATAL: {a.data} md5 {got} != pinned {a.expected_md5}")
    rows = tf.load_rows(a.data, expected_effort=tf.V1_EFFORT, forbid_repo=HOLDOUT_REPO)
    summary = tf.summarize(rows)
    print(f"[tenthman] schema OK: {json.dumps(summary)}", flush=True)
    if a.validate_only:
        return 0

    records = [tf.training_record(r) for r in rows]
    stats = render_and_measure(records, a.tokenizer, a.max_length)
    print(f"[tenthman] real tokens (Inkling-2-Mini template, effort rendered): {json.dumps(stats)}", flush=True)

    work = Path(a.work_dir or os.environ.get("BT_SCRATCH_DIR") or "/tmp") / "tenthman-v1"
    data_dir = work / "dataset"
    data_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "train.jsonl", "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    ckpt_root = os.environ.get("BT_CHECKPOINT_DIR")
    if a.output_dir is None and ckpt_root is None and not a.prepare_only:
        raise SystemExit("FATAL: BT_CHECKPOINT_DIR unset (checkpointing disabled?) and no --output-dir: "
                         "checkpoints would not be synced")
    output_dir = Path(a.output_dir or ckpt_root or work)
    cfg = halo_config(data_dir, output_dir, a)
    cfg_path = work / "tenthman-v1-sft.yaml"
    import yaml  # PyYAML ships with transformers/datasets

    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    (work / "token_stats.json").write_text(json.dumps(stats, indent=1))
    print(f"[tenthman] wrote {data_dir / 'train.jsonl'} and {cfg_path}", flush=True)
    if a.prepare_only:
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("token_stats.json", "tenthman-v1-sft.yaml"):
        (output_dir / name).write_text((work / name).read_text())
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               PYTHONPATH=os.pathsep.join(filter(None, [a.halo_root, os.environ.get("PYTHONPATH")])))
    cmd = [sys.executable, str(Path(a.halo_root) / "scripts" / "training" / "sft.py"), str(cfg_path)]
    print(f"[tenthman] launching: {' '.join(cmd)}", flush=True)
    os.chdir(a.halo_root); os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except tf.RowSchemaError as e:
        print(f"FATAL: dataset schema check failed: {e}", file=sys.stderr)
        sys.exit(2)
