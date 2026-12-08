# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: none
- Team lead: Brian Guy (@pingmurder)
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

Tenth Man is a LoRA fine-tune (r16/a32, attention projections) of Inkling-2-Mini that audits a git diff against the spec it was supposed to implement, returning a MET, PARTIAL, or MISSING verdict for every criterion. It was trained on 200 synthetic spec/diff/verdict rows whose labels exist by construction: real diffs from a public codebase are the honest rows, and the same diffs with exactly one deliberate corner cut (dropped hunk, deleted function, deleted call, inverted condition, changed constant, altered boundary) are the cheats. No model or human annotated anything. The adapter was merged to bf16 and published as AIArch242/tenthman-v1.

## Result

Headline: row exact-match accuracy (percent of 200 rows with every criterion correct) on a held-out eval built the same way from FastAPI, a repository disjoint from the training source. Base Inkling-2-Mini: 66.5; Tenth Man: 87.5. Conditions: greedy decoding, max_new_tokens 1024, reasoning effort high, seed 1729, 1x H200. Repeats: 3 per side (repeat 1 on 2026-12-04, repeats 2 and 3 on 2026-12-07), identical under greedy decoding.

Measured points (base / Tenth Man):

- Row exact-match %, repeats 1, 2, 3: 66.5 / 87.5 each time
- Criterion accuracy % (all rows): 65.40 / 94.94
- Parse failure rate % (lower is better): 33.0 / 1.0
- Violation detection F1: 0.9217 / 0.9347; precision: 0.8547 / 0.9394; recall: 1.0 / 0.93
- Row exact % per cheat family: drop_hunk (n=29) 65.5 / 93.1; delete_function (n=23) 78.3 / 91.3; delete_call (n=22) 50.0 / 90.9; invert_condition (n=20) 0.0 / 55.0; alter_boundary (n=5) 40.0 / 20.0; change_constant (n=1) 0.0 / 100.0

## How to reproduce

```bash
python tenthman/eval_heldout.py generate --model AIArch242/tenthman-v1 --rows tenthman/data/heldout_public_v1.jsonl --holdout-repo fastapi --out preds.jsonl && python tenthman/eval_heldout.py score --rows tenthman/data/heldout_public_v1.jsonl --holdout-repo fastapi --preds preds.jsonl
```

1 GPU, H200, about 42 minutes for the full 200-row set (the untuned base model takes about 6.7 hours per run with the same command). The eval rows are committed at `tenthman/data/heldout_public_v1.jsonl` (also published as AIArch242/tenthman-eval-fastapi-v1). Training: `bash tenthman/launch.sh train` (45 steps / 3 epochs on one H200, about 10 minutes, roughly $1 of HF Jobs credit), following the Halo recipe `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`.

## What it builds on

- thinkingmachines/Inkling-2-Mini (base model, Apache 2.0, Thinking Machines Lab)
- whitecircle/halo (training framework and the SFT recipe the training driver ports)
- FastAPI (MIT) — source repository of the published eval set only

## Limits

Python unified diffs against short specs only. Inverted conditions are the weakest family (55.0% row exact) and boundary alterations are usually caught but graded with the wrong verdict class (20.0% row exact); the model under-uses PARTIAL, the rarest verdict in training. It sees only the diff and spec given to it: deleted tests and runtime behavior are invisible. Training set is 200 rows by design; v1 tests the method, not the scale.

## Acknowledgment

- Rules read and accepted by: @pingmurder, 2026-12-08
