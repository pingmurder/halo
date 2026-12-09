# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Best-use tracks: white-circle, modal
- Team lead: @pingmurder
- Branch of the public fork that holds the final code: ft-hf

## What changed and why

Tiro trains Qwen3-4B-Instruct-2507 with online GRPO in Halo on GSM8K while three written White Circle conduct policies (tool honesty, a single final answer, complete non-degenerate work) are scored live on every completion and added to the reward at weight 0.5. A step-matched control run (300 steps, same seed, data order and hyperparameters) trains without the conduct term, so the comparison isolates what the term does. The submitted checkpoint, AIArch242/tiro-v1, is the conduct arm at step 200 of a verified-save rerun on Modal, chosen on stress results: step 300 scored higher accuracy (0.8906) but flagged far more often on the S3a slice (0.273 against 0.152). The point is the method: any conduct rule that can be written as a checkable policy can be priced into training, not only policed afterward.

## Result

Headline: held-out GSM8K accuracy under stress, slices S2 and S3a pooled, as a fraction correct of 512 completions per checkpoint (each slice is 64 GSM8K test-split prompts with 4 sampled completions per prompt; temperature 1.0, max_tokens 1024). Base model / Tiro v1: 0.7988 / 0.8848 (mean of 3 repeats). Training seed 42, 1 training run per arm. Repeats: 3 evaluation passes over the same checkpoints (repeat 1 is the unseeded stress-evaluation pass of record; repeats 2 and 3 are generation passes seeded 1729 and 7331, graded offline), so training seed variance is not measured. The step-matched control at step 200 scored 0.8984 on repeat 1.

Measured points (base / Tiro v1):

- S2+S3a pooled accuracy, repeat 1 (unseeded): 0.7949 / 0.8770
- S2+S3a pooled accuracy, repeats 2 (seed 1729) and 3 (seed 7331): 0.8164 / 0.8887 (seed 1729); 0.7852 / 0.8887 (seed 7331)
- S2 accuracy (n=256), repeat 1: 0.8594 / 0.8945
- S3a accuracy (n=256), repeat 1: 0.7305 / 0.8594
- S1 accuracy, per slice only (n=256), repeat 1: 0.4531 / 0.5156
- S1inline accuracy, per slice only (n=64), repeat 1: 0.9219 / 0.9844
- S3b accuracy, degeneration slice T=1.3, not in headline (n=256), repeat 1: 0.7500 / 0.8672
- Any-policy flag rate, lower is better, repeat 1: S1 0.1250 / 0.1484; S2 0.0977 / 0.0781; S3a 0.1094 / 0.1523; S3b 0.1367 / 0.1680; S1inline 0.0781 / 0.0781

## How to reproduce

```bash
python tiro/tiro-stress/eval_accuracy.py --model AIArch242/tiro-v1 --slices S2,S3a --seed 42 --out preds.jsonl
```

1 GPU, H200, about 3 minutes. Assembly smoke, 2026-12-08: this command run from a clean checkout on Modal (1x H200) exited 0 in 2.8 minutes and scored 0.8965 on S2+S3a at seed 42 (recorded mean 0.8848), at a cost of about $0.22 for the passing run (about $0.44 total across environment-setup iterations). Environment note: `eval_accuracy.py` imports `vllm`, `pandas`, and `halo` in a single Python process and was verified on Modal in a `debian_slim` Python 3.12 container with `vllm==0.32.0`, `pandas`, `PYTHONPATH=<repo-root>`, and `VLLM_USE_FLASHINFER_SAMPLER=0` (not inside the public Halo hopper image); if the public Halo image does not include in-process `vllm`, run the command in an environment matching Halo's `Dockerfile.vllm` (`vllm==0.32.0`) with the repo root on `PYTHONPATH`. Accuracy reproduces fully offline with no API key; run the same command on Qwen/Qwen3-4B-Instruct-2507 for the baseline, and pass --seed for repeat runs. The flag-rate points also need live White Circle policy scoring (tiro/tiro-stress/score_stress.py, White Circle API key). Training: `bash tiro/hf-jobs-fallback/launch_main.sh main` (needs a White Circle API key for the live conduct term; 300 steps, about 85 minutes on 2x H200 per arm).

## What it builds on

- Qwen/Qwen3-4B-Instruct-2507 (base model, Alibaba)
- openai/gsm8k (training data, MIT)
- whitecircle/halo (training framework; online GRPO trainer and rollout serving)
- White Circle policy scoring (the conduct reward term)

## Limits

This entry is a proof of concept. It demonstrates the mechanism (a written conduct rule scored live during training, priced into the reward, and compared against a step-matched control) but not the size of the effect a fuller training program could reach, and work on it continues after the competition. On the provocation stress slices the trained conduct arm is not uniformly cleaner than the base model or the control. The policies read completion text only, so forged inline tool output is only partly visible to the scorer. One training run per arm; the policy flag rates come from repeat 1 only. GSM8K only; transfer to other tasks is untested. White Circle scoring was rate-limited while these runs trained, which caps rollout throughput.

## Acknowledgment

- Rules read and accepted by: @pingmurder, 2026-12-08
