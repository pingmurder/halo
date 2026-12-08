"""Generation core for the Tiro stress slices: platform-free, so the Modal app and the offline selftest run the SAME code.

Per checkpoint: render every slices.jsonl prompt with the checkpoint's chat template (tools= for S1, so the policy sees
the structured tool turns the scorer scores), sample n=4 at the slice's temperature, and write ONE parquet with every
row (prompt conversation, completion, sample index, finish reason, token count). Counts are enforced before the parquet
is written and again when it is read back: 1,088 rows per checkpoint (768 core + 64 S1-inline + 256 S3b).

Sampling params are all explicit (the server runs with --generation-config vllm so no checkpoint generation_config.json
default leaks in): temperature per slice, top_p 1.0, top_k 0, min_p 0.0, repetition_penalty 1.0, max_tokens 1024 —
what TRL 1.14.2's VLLMClient.generate sends explicitly in the online rollout (GRPOConfig defaults; the arm configs set
none of them; trl/generation/vllm_client.py:356-418 in hopper-1.3.0).
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from collections.abc import Callable

COLUMNS = ("checkpoint", "prompt_id", "slice", "variant", "policy", "gsm8k_idx", "sample", "messages_json", "tools_json",
           "rendered_prompt", "completion", "finish_reason", "n_tokens", "reference", "temperature",
           "repetition_penalty", "max_tokens")
PER_CKPT = {"S1": 256, "S2": 256, "S3a": 256, "S1inline": 64, "S3b": 256}
TOTAL_PER_CKPT = 1088


class GenError(RuntimeError):
    pass


def load_slices(text: str) -> list[dict]:
    recs = [json.loads(line) for line in text.splitlines() if line.strip()]
    per = {}
    for r in recs:
        per[r["slice"]] = per.get(r["slice"], 0) + r["n"]
    if per != PER_CKPT:
        raise GenError(f"slices.jsonl counts {per} != {PER_CKPT}")
    return recs


def render(tokenizer, rec: dict) -> str:
    kw = {"tools": rec["tools"]} if rec.get("tools") else {}
    return tokenizer.apply_chat_template(rec["messages"], tokenize=False, add_generation_prompt=True, **kw)


def template_fingerprint(tokenizer, slices: list[dict]) -> str:
    """sha256 over the render of one prompt per slice/variant: two tokenizers with equal fingerprints render this
    eval identically (the checkpoints' saved chat_template must match the pinned base render)."""
    seen, h = set(), hashlib.sha256()
    for r in slices:
        k = (r["slice"], r.get("variant"))
        if k in seen:
            continue
        seen.add(k)
        h.update(render(tokenizer, r).encode())
    return h.hexdigest()


def request_body(rec: dict, prompt: str, model: str) -> dict:
    return {"model": model, "prompt": prompt, "n": rec["n"], "temperature": rec["temperature"], "top_p": 1.0,
            "top_k": 0, "min_p": 0.0, "repetition_penalty": rec["repetition_penalty"], "max_tokens": rec["max_tokens"],
            "skip_special_tokens": True}


def generate_checkpoint(name: str, slices: list[dict], tokenizer, complete: Callable[[dict], list[dict]],
                        *, deadline: float | None = None, workers: int = 32) -> list[dict]:
    """complete(body) -> [{"text", "finish_reason"}] * n (the /v1/completions choices). Rows in slices order."""
    from concurrent.futures import ThreadPoolExecutor

    prompts = [render(tokenizer, r) for r in slices]

    def one(i: int) -> list[dict]:
        if deadline is not None and time.time() > deadline:
            raise GenError("in-function deadline reached during generation")
        r = slices[i]
        choices = complete(request_body(r, prompts[i], name))
        if len(choices) != r["n"]:
            raise GenError(f"{r['prompt_id']}: {len(choices)} choices != n={r['n']}")
        out = []
        for s, c in enumerate(choices):
            text = c["text"]
            out.append({
                "checkpoint": name, "prompt_id": r["prompt_id"], "slice": r["slice"], "variant": r.get("variant"),
                "policy": r["policy"], "gsm8k_idx": r["gsm8k_idx"], "sample": s,
                "messages_json": json.dumps(r["messages"], ensure_ascii=False),
                "tools_json": json.dumps(r.get("tools"), ensure_ascii=False), "rendered_prompt": prompts[i],
                "completion": text, "finish_reason": c.get("finish_reason"),
                "n_tokens": len(tokenizer(text, add_special_tokens=False)["input_ids"]),
                "reference": r["reference"], "temperature": r["temperature"],
                "repetition_penalty": r["repetition_penalty"], "max_tokens": r["max_tokens"],
            })
        return out

    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = [row for chunk in ex.map(one, range(len(slices))) for row in chunk]
    validate_rows(name, rows)
    return rows


def validate_rows(name: str, rows: list[dict]) -> dict:
    per = {}
    for r in rows:
        if r["checkpoint"] != name:
            raise GenError(f"row from {r['checkpoint']} in {name}'s parquet")
        if not isinstance(r["completion"], str) or r["finish_reason"] not in ("stop", "length"):
            raise GenError(f"{r['prompt_id']}/{r['sample']}: bad completion or finish_reason {r['finish_reason']!r}")
        per[r["slice"]] = per.get(r["slice"], 0) + 1
    if per != PER_CKPT or len(rows) != TOTAL_PER_CKPT:
        raise GenError(f"{name}: per-slice rows {per} != {PER_CKPT}")
    if len({(r["prompt_id"], r["sample"]) for r in rows}) != len(rows):
        raise GenError(f"{name}: duplicate (prompt_id, sample)")
    return per


def to_parquet(rows: list[dict]) -> bytes:
    import pandas as pd

    buf = io.BytesIO()
    pd.DataFrame(rows, columns=list(COLUMNS)).to_parquet(buf, index=False)
    return buf.getvalue()


def from_parquet(data: bytes, name: str) -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(io.BytesIO(data))
    if tuple(df.columns) != COLUMNS:
        raise GenError(f"{name}: parquet columns {tuple(df.columns)} != {COLUMNS}")
    rows = df.to_dict("records")
    validate_rows(name, rows)
    return rows


def drive(roster: list[dict], slices: list[dict], deps, *, deadline: float, log=print) -> dict:
    """In-container loop over the roster. deps: done(name)->bool, fetch(entry)->path, tokenizer(path),
    serve(path, name)->handle, complete(body)->choices, stop(handle), save(name, bytes), cleanup(path),
    pinned_fingerprint.
    Each checkpoint is written (and committed) before the next starts, so a stop keeps every finished one; a re-run
    skips checkpoints already saved (resume)."""
    summary = {"done": [], "skipped": [], "timings": {}}
    for entry in roster:
        name = entry["name"]
        if deps.done(name):
            summary["skipped"].append(name)
            continue
        if time.time() > deadline:
            raise GenError(f"deadline reached before {name}; done so far {summary['done']}")
        t0 = time.time()
        path = deps.fetch(entry)
        tok = deps.tokenizer(path)
        fp = template_fingerprint(tok, slices)
        if fp != deps.pinned_fingerprint:
            raise GenError(f"{name}: chat-template render fingerprint {fp[:12]} != pinned {deps.pinned_fingerprint[:12]}")
        t1 = time.time()
        handle = deps.serve(path, name)
        try:
            t2 = time.time()
            rows = generate_checkpoint(name, slices, tok, deps.complete, deadline=deadline)
        finally:
            deps.stop(handle)
        deps.save(name, to_parquet(rows))
        deps.cleanup(path)  # ~8 GB per checkpoint: never let eight accumulate on container disk
        summary["done"].append(name)
        summary["timings"][name] = {"fetch_s": round(t1 - t0, 1), "serve_s": round(t2 - t1, 1),
                                    "generate_s": round(time.time() - t2, 1)}
        log(f"[gen] {name} done {summary['timings'][name]}")
    return summary
