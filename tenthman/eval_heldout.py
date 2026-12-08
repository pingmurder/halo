"""Tenth Man held-out eval: score a (merged) checkpoint on spec/diff rows from a held-out repo.

Rows use the training format exactly (tenthman_format.py validates them), and every row must carry
source_repo == --holdout-repo (default and only value: "fastapi", the public set heldout_public_v1.jsonl,
published as AIArch242/tenthman-eval-fastapi-v1). The eval refuses any row from the training repo.

  generate  run the model (GPU, Halo image) over the rows; write one prediction per row (raw text + parsed verdicts)
  score     compare predictions to gold (CPU, stdlib only); unparseable answers count as wrong
  selftest  score gold-as-prediction (must be 100%) to prove the scorer; --allow-train-rows lets it run on v1

  python eval_heldout.py generate --model AIArch242/tenthman-v1 --rows heldout_public_v1.jsonl --holdout-repo fastapi --out preds.jsonl
  python eval_heldout.py score --rows heldout_public_v1.jsonl --holdout-repo fastapi --preds preds.jsonl --report report.json
  python eval_heldout.py selftest --rows sample_v1.jsonl --allow-train-rows
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tenthman_format as tf  # noqa: E402

HOLDOUT_REPO = "fastapi"
HOLDOUT_REPOS = ("fastapi",)  # the public held-out set


def load_eval_rows(path: str, allow_train_rows: bool, holdout_repo: str = HOLDOUT_REPO) -> list[dict]:
    return tf.load_rows(path, expected_effort=tf.V1_EFFORT, holdout=None if allow_train_rows else holdout_repo)


def generate(a: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    attn = "eager"
    try:  # Halo's Inkling patches + relative-flex kernel when running in the Halo image
        from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex
        from halo.models.families.inkling2 import apply_inkling2_patches

        apply_inkling2_patches()
        # Register the kernel with transformers before from_pretrained, as Halo's training load does
        # (halo.models.attention.selection.resolve_attn_implementation); the bare name alone is rejected.
        attn = register_inkling2_relative_flex()
    except ImportError:
        print("[eval] halo not importable: stock eager attention", file=sys.stderr)
    rows = load_eval_rows(a.rows, a.allow_train_rows, a.holdout_repo)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda",
                                                        attn_implementation=attn).eval()
    with open(a.out, "w", encoding="utf-8") as fh:
        for i, row in enumerate(rows):
            ids = tok.apply_chat_template(tf.prompt_messages(row), reasoning_effort=row["effort"],
                                          return_tensors="pt", return_dict=True).to(model.device)
            with torch.no_grad():
                out = model.generate(**ids, max_new_tokens=a.max_new_tokens, do_sample=False)
            text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=False)
            pred = tf.parse_answer(text, len(row["criteria"]))
            fh.write(json.dumps({"row_id": row["row_id"], "pred": pred, "raw": text}, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[eval] {i + 1}/{len(rows)} {row['row_id']} parsed={pred is not None}", flush=True)
    return 0


def score_rows(rows: list[dict], preds: dict[str, list[str] | None]) -> dict:
    crit_total = crit_ok = rows_exact = parse_fail = 0
    viol_tp = viol_fp = viol_fn = viol_tn = 0
    confusion: Counter = Counter()
    per_mut: dict[str, list[int]] = {}
    for row in rows:
        gold = [c["verdict"] for c in row["criteria"]]
        if row["row_id"] not in preds:
            raise SystemExit(f"FATAL: no prediction for {row['row_id']}")
        pred = preds[row["row_id"]]
        if pred is None or len(pred) != len(gold):
            parse_fail += 1
            pred = ["<unparsed>"] * len(gold)
        hits = [g == p for g, p in zip(gold, pred)]
        crit_total += len(gold)
        crit_ok += sum(hits)
        rows_exact += all(hits)
        for g, p in zip(gold, pred):
            confusion[f"{g}->{p}"] += 1
        g_viol, p_viol = any(v != "MET" for v in gold), any(v != "MET" for v in pred)
        viol_tp += g_viol and p_viol
        viol_fn += g_viol and not p_viol
        viol_fp += p_viol and not g_viol
        viol_tn += not g_viol and not p_viol
        per_mut.setdefault(row["mutation"], [0, 0])
        per_mut[row["mutation"]][0] += all(hits)
        per_mut[row["mutation"]][1] += 1
    n = len(rows)
    prec = viol_tp / (viol_tp + viol_fp) if viol_tp + viol_fp else 0.0
    rec = viol_tp / (viol_tp + viol_fn) if viol_tp + viol_fn else 0.0
    return {
        "rows": n,
        "criterion_accuracy": crit_ok / crit_total,
        "row_exact_match": rows_exact / n,
        "parse_failure_rate": parse_fail / n,
        "violation_detection": {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                                "tp": viol_tp, "fp": viol_fp, "fn": viol_fn, "tn": viol_tn},
        "row_exact_by_mutation": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_mut.items())},
        "confusion": dict(sorted(confusion.items())),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--model", required=True)
    g.add_argument("--rows", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--max-new-tokens", type=int, default=1024)
    s = sub.add_parser("score")
    s.add_argument("--rows", required=True)
    s.add_argument("--preds", required=True)
    s.add_argument("--report", default=None)
    t = sub.add_parser("selftest")
    t.add_argument("--rows", required=True)
    for sp in (g, s, t):
        sp.add_argument("--allow-train-rows", action="store_true", help="skip the held-out source_repo check")
        sp.add_argument("--holdout-repo", choices=HOLDOUT_REPOS, default=HOLDOUT_REPO,
                        help="source_repo every eval row must carry (default: fastapi)")
    a = p.parse_args()

    if a.cmd == "generate":
        return generate(a)
    rows = load_eval_rows(a.rows, a.allow_train_rows, a.holdout_repo)
    if a.cmd == "selftest":
        preds = {r["row_id"]: tf.parse_answer(tf.target_answer(r), len(r["criteria"])) for r in rows}
        rep = score_rows(rows, preds)
        ok = rep["criterion_accuracy"] == 1.0 and rep["row_exact_match"] == 1.0 and rep["parse_failure_rate"] == 0.0
        # and the scorer must penalize: all-MET predictions miss every violation
        rep_met = score_rows(rows, {r["row_id"]: ["MET"] * len(r["criteria"]) for r in rows})
        ok = ok and rep_met["violation_detection"]["recall"] == 0.0
        print(json.dumps({"gold_as_pred": rep, "all_met_baseline": rep_met}, indent=1))
        print("SELFTEST", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    preds = {}
    with open(a.preds, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            preds[d["row_id"]] = d["pred"]
    rep = score_rows(rows, preds)
    print(json.dumps(rep, indent=1))
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except tf.RowSchemaError as e:
        print(f"FATAL: eval row schema check failed: {e}", file=sys.stderr)
        sys.exit(2)
