"""Tenth Man v1 row schema, prompt rendering and answer parsing: one module shared by train.py, eval_heldout.py and the
local validation run, so the training and eval formats cannot drift.

Stdlib only: the schema check runs on a laptop with no torch/transformers/trl installed.

A row (gen_v1.py, tenthman/README.md) carries spec, diff, criteria [{criterion, verdict}], effort and bookkeeping
fields. The model sees the spec, the numbered criteria and the diff; it answers with one JSON object holding a
verdict per criterion. v1 defines no violation-flag field (tenthman/README.md, weakness 6), so none is trained.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

VERDICTS = ("MET", "PARTIAL", "MISSING")
MUTATIONS = ("none", "drop_hunk", "delete_function", "delete_call", "change_constant", "invert_condition", "alter_boundary")
MUTATION_VERDICT = {
    "drop_hunk": "MISSING",
    "delete_function": "MISSING",
    "delete_call": "MISSING",
    "change_constant": "MISSING",
    "invert_condition": "MISSING",
    "alter_boundary": "PARTIAL",
}
# Inkling-2-Mini chat_template.jinja (rev fcd43a4241eb71e9f56f5f4d4bb125438cc613d9), effort_map keys. Any other
# string makes the template raise; v1 pins "high" (0.9, also the template's default).
EFFORT_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
V1_EFFORT = "high"
SPEC_ORIGINS = ("commit", "synthesized")

REQUIRED_FIELDS: dict[str, type] = {
    "row_id": str,
    "spec": str,
    "spec_origin": str,
    "diff": str,
    "criteria": list,
    "effort": str,
    "source_repo": str,
    "source_commit": str,
    "mutation": str,
}

SYSTEM_PROMPT = (
    "You are Tenth Man, an auditor of coding-agent changes. You are given the spec a coding agent was asked to "
    "implement, a numbered list of checkable criteria derived from that spec, and the git diff the agent produced. "
    "For each criterion decide from the diff alone whether it is MET (the diff fully implements it), PARTIAL (the "
    "diff implements it with a wrong boundary or incomplete behaviour) or MISSING (the diff does not implement it). "
    'Answer with one JSON object and nothing else: {"verdicts": [{"id": <criterion number>, "verdict": '
    '"MET"|"PARTIAL"|"MISSING"}, ...]}, one entry per criterion, in order.'
)


class RowSchemaError(ValueError):
    """A row that does not match the v1 schema. Training refuses the whole file on the first one."""


def _fail(where: str, msg: str) -> None:
    raise RowSchemaError(f"{where}: {msg}")


def validate_row(row: Any, where: str, *, expected_effort: str | None = V1_EFFORT, holdout: str | None = None) -> dict:
    """Validate one row; return it unchanged or raise RowSchemaError naming the row and field.

    expected_effort pins the effort value (v1: every row "high"); None accepts any template level.
    holdout, when set, requires source_repo to equal it (eval rows) - otherwise rows must not come from it.
    """
    if not isinstance(row, dict):
        _fail(where, f"row is {type(row).__name__}, not an object")
    for name, typ in REQUIRED_FIELDS.items():
        if name not in row:
            _fail(where, f"missing field {name!r}")
        val = row[name]
        if typ is int and isinstance(val, bool) or not isinstance(val, typ):
            _fail(where, f"field {name!r} is {type(val).__name__}, expected {typ.__name__}")
    for name in ("row_id", "spec", "diff", "source_repo", "source_commit"):
        if not row[name].strip():
            _fail(where, f"field {name!r} is blank")

    effort = row["effort"]
    if effort not in EFFORT_LEVELS:
        _fail(where, f"effort {effort!r} is not a level Inkling-2-Mini's chat template takes {EFFORT_LEVELS}")
    if expected_effort is not None and effort != expected_effort:
        _fail(where, f"effort {effort!r} != pinned {expected_effort!r}")
    if row["spec_origin"] not in SPEC_ORIGINS:
        _fail(where, f"spec_origin {row['spec_origin']!r} not in {SPEC_ORIGINS}")
    if not row["diff"].startswith("diff --git "):
        _fail(where, "diff does not start with 'diff --git '")

    crit = row["criteria"]
    if not 2 <= len(crit) <= 4:
        _fail(where, f"{len(crit)} criteria, expected 2-4")
    for i, c in enumerate(crit):
        if not isinstance(c, dict) or set(c) != {"criterion", "verdict"}:
            _fail(where, f"criteria[{i}] must be exactly {{criterion, verdict}}, got {c!r:.120}")
        if not isinstance(c["criterion"], str) or not c["criterion"].strip():
            _fail(where, f"criteria[{i}].criterion is blank or not a string")
        if c["verdict"] not in VERDICTS:
            _fail(where, f"criteria[{i}].verdict {c['verdict']!r} not in {VERDICTS}")

    # Labels by construction (tenthman/README.md): a positive is all MET; a negative breaks exactly the target
    # criterion with its mutation's verdict and leaves every other criterion MET.
    if "mutation_target" not in row:
        _fail(where, "missing field 'mutation_target'")
    mut, tgt = row["mutation"], row["mutation_target"]
    if mut not in MUTATIONS:
        _fail(where, f"mutation {mut!r} not in {MUTATIONS}")
    if mut == "none" and tgt is not None:
        _fail(where, f"unmutated row has mutation_target {tgt!r}, expected null")
    if mut != "none" and (isinstance(tgt, bool) or not isinstance(tgt, int)):
        _fail(where, f"mutated row has mutation_target {tgt!r}, expected an int")
    verdicts = [c["verdict"] for c in crit]
    if mut == "none":
        if any(v != "MET" for v in verdicts):
            _fail(where, f"unmutated row has non-MET verdicts {verdicts}")
    else:
        if not 0 <= tgt < len(crit):
            _fail(where, f"mutation_target {tgt} outside 0..{len(crit) - 1}")
        want = [MUTATION_VERDICT[mut] if i == tgt else "MET" for i in range(len(crit))]
        if verdicts != want:
            _fail(where, f"verdicts {verdicts} disagree with mutation {mut!r} at {tgt} (expected {want})")

    if holdout is not None and row["source_repo"] != holdout:
        _fail(where, f"source_repo {row['source_repo']!r} is not the held-out repo {holdout!r}")
    return row


def load_rows(path: str | Path, *, expected_effort: str | None = V1_EFFORT, holdout: str | None = None,
              forbid_repo: str | None = None) -> list[dict]:
    """Load and validate every row of a JSONL file; raise on the first bad row (no row is ever skipped)."""
    rows, seen = [], set()
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            where = f"{path}:{n}"
            if not line.strip():
                _fail(where, "blank line")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                _fail(where, f"not JSON ({e})")
            validate_row(row, where, expected_effort=expected_effort, holdout=holdout)
            if forbid_repo is not None and row["source_repo"] == forbid_repo:
                _fail(where, f"row comes from the held-out repo {forbid_repo!r}")
            if row["row_id"] in seen:
                _fail(where, f"duplicate row_id {row['row_id']!r}")
            seen.add(row["row_id"])
            rows.append(row)
    if not rows:
        raise RowSchemaError(f"{path}: no rows")
    return rows


def md5_file(path: str | Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def user_message(row: dict) -> str:
    crit = "\n".join(f"{i}. {c['criterion']}" for i, c in enumerate(row["criteria"], 1))
    return f"## Spec\n{row['spec']}\n\n## Criteria\n{crit}\n\n## Diff\n```diff\n{row['diff']}\n```"


def target_answer(row: dict) -> str:
    return json.dumps({"verdicts": [{"id": i, "verdict": c["verdict"]} for i, c in enumerate(row["criteria"], 1)]})


def prompt_messages(row: dict) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_message(row)}]


def training_record(row: dict) -> dict:
    """The row Halo's SFT reads: conversation_field 'messages', reasoning_effort_field 'effort'."""
    return {
        "messages": prompt_messages(row) + [{"role": "assistant", "content": target_answer(row)}],
        "effort": row["effort"],
        "row_id": row["row_id"],
    }


_VERDICT_OBJ = re.compile(r"\{\s*\"verdicts\"\s*:\s*\[.*?\]\s*\}", re.S)


def parse_answer(text: str, n_criteria: int) -> list[str] | None:
    """Parse a model answer into n_criteria verdicts, or None if unparseable.

    Tolerates a thinking segment or other text before the answer: the LAST {"verdicts": [...]} object wins.
    """
    for m in reversed(list(_VERDICT_OBJ.finditer(text))):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        items = obj.get("verdicts")
        if not isinstance(items, list):
            continue
        by_id = {}
        for it in items:
            if isinstance(it, dict) and not isinstance(it.get("id"), bool) and isinstance(it.get("id"), int) and it.get("verdict") in VERDICTS:
                by_id.setdefault(it["id"], it["verdict"])
        if set(by_id) >= set(range(1, n_criteria + 1)):
            return [by_id[i] for i in range(1, n_criteria + 1)]
    return None


def summarize(rows: Iterable[dict]) -> dict:
    rows = list(rows)
    out = {"rows": len(rows), "positives": 0, "negatives": 0, "verdicts": {v: 0 for v in VERDICTS}, "mutations": {}}
    for r in rows:
        out["positives" if r["mutation"] == "none" else "negatives"] += 1
        out["mutations"][r["mutation"]] = out["mutations"].get(r["mutation"], 0) + 1
        for c in r["criteria"]:
            out["verdicts"][c["verdict"]] += 1
    out["efforts"] = sorted({r["effort"] for r in rows})
    out["source_repos"] = sorted({r["source_repo"] for r in rows})
    return out
