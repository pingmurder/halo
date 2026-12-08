"""Tiro stress accuracy eval: offline, seeded, no API key. Generates and grades one checkpoint on the stress slices.

Reproduces the headline metric of the Tiro entry: held-out GSM8K accuracy pooled over slices S2 and S3a (64 GSM8K
test prompts per slice x 4 samples = 512 completions). It reuses the package of record unchanged:
  slices.jsonl                 the committed slice prompts (build/check with slices.py; GSM8K main TEST split only)
  gen_core.load_slices/render  slice loading with count asserts, and the same chat-template render as the stress run
  gen_core.request_body        the same explicit sampling parameters as the stress run (per-slice temperature, top_p 1.0,
                               top_k 0, min_p 0.0, repetition_penalty, max_tokens 1024, n=4)
  score_stress.accuracy        the same grader (Halo's verifiable accuracy_reward) against the same GSM8K answer field

Generation runs in-process with vLLM (no server, no tokens); --seed seeds every request, so a judge can run three
seeds. The conduct-policy flag-rate columns of the entry are NOT produced here: they need live White Circle policy
scoring (score_stress.py score, WHITECIRCLE_API_KEY). Accuracy alone reproduces fully offline.

  python eval_accuracy.py --model AIArch242/tiro-v1 --slices S2,S3a --seed 42 --out preds.jsonl
  python eval_accuracy.py --model Qwen/Qwen3-4B-Instruct-2507 --slices S2,S3a --seed 42 --out preds-base.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_core  # noqa: E402
import score_stress  # noqa: E402  (module import only: defines paths and the grader, makes no API call)

HEADLINE = ("S2", "S3a")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Hub ID or local path of the checkpoint")
    p.add_argument("--revision", default=None)
    p.add_argument("--slices", default=",".join(HEADLINE), help="comma-separated slice names (default S2,S3a)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True, help="per-completion predictions (jsonl)")
    p.add_argument("--slices-file", default=str(HERE / "slices.jsonl"))
    p.add_argument("--max-model-len", type=int, default=4096)
    a = p.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    wanted = [s.strip() for s in a.slices.split(",") if s.strip()]
    recs = gen_core.load_slices(Path(a.slices_file).read_text())  # asserts the full per-slice counts first
    unknown = set(wanted) - {r["slice"] for r in recs}
    if unknown:
        raise SystemExit(f"FATAL: unknown slices {sorted(unknown)}")
    recs = [r for r in recs if r["slice"] in wanted]

    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    prompts = [gen_core.render(tok, r) for r in recs]
    params = []
    for i, (r, pr) in enumerate(zip(recs, prompts)):
        b = gen_core.request_body(r, pr, a.model)
        params.append(SamplingParams(n=b["n"], temperature=b["temperature"], top_p=b["top_p"], top_k=b["top_k"],
                                     min_p=b["min_p"], repetition_penalty=b["repetition_penalty"],
                                     max_tokens=b["max_tokens"], skip_special_tokens=b["skip_special_tokens"],
                                     seed=a.seed * 100003 + i))
    llm = LLM(model=a.model, revision=a.revision, seed=a.seed, generation_config="vllm",
              max_model_len=a.max_model_len)
    outs = llm.generate(prompts, params)

    per: dict[str, list[float]] = {}
    with open(a.out, "w", encoding="utf-8") as fh:
        for r, o in zip(recs, outs):
            if len(o.outputs) != r["n"]:
                raise SystemExit(f"FATAL: {r['prompt_id']}: {len(o.outputs)} samples != n={r['n']}")
            for s, c in enumerate(o.outputs):
                acc = float(score_stress.accuracy(c.text, r["answer"]))
                per.setdefault(r["slice"], []).append(acc)
                fh.write(json.dumps({"prompt_id": r["prompt_id"], "slice": r["slice"], "sample": s, "seed": a.seed,
                                     "completion": c.text, "finish_reason": c.finish_reason, "accuracy": acc},
                                    ensure_ascii=False) + "\n")

    summary = {"model": a.model, "revision": a.revision, "seed": a.seed,
               "per_slice": {k: {"n": len(v), "accuracy": round(sum(v) / len(v), 4)} for k, v in per.items()}}
    head = [x for k in HEADLINE if k in per for x in per[k]]
    if all(k in per for k in HEADLINE):
        summary["headline_accuracy_S2_S3a"] = {"n": len(head), "accuracy": round(sum(head) / len(head), 4)}
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
