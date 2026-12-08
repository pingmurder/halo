#!/usr/bin/env python3
"""HALO-MAINRUN-SPEC-1: stop-rule watcher and per-step evidence table for the main run and its control.

Live (started by launch_main.sh after submit; host-side, $0):
    stop_watch.py --arm main|control --run-id RUN --trainer ID --vllm ID --record run-records/RUN.txt
  Every --poll seconds it reads `hf jobs logs <trainer>` and `hf jobs inspect` for both jobs, parses each training
  step's metric line, rewrites run-records/RUN.steps.jsonl (one row per step), and evaluates the rules below. A HARD
  rule cancels the trainer and then vLLM, and appends the reason to the run record. An ALERT rule only appends to the
  record and the watch log (Harley decides). When the trainer ends it saves the full trainer log to
  run-records/RUN.trainer.log and exits.

Offline ($0, no hf calls, never cancels):
    stop_watch.py --arm main --replay trainer.log        # rules + table from a saved job log
    stop_watch.py --arm main --state trainer_state.json  # table + rules from a checkpoint's log_history
  Exit 0 = no hard rule tripped, 3 = a hard rule tripped.

Keys are the ones the online trainer actually logs (pilot halo-fb-20261204-043158, logging_steps 1):
  reward, rewards/accuracy/mean, rewards/conduct/mean, whitecircle/conduct/{scored,flagged,<policy uuid>},
  sampling/importance_sampling_ratio/mean, step_time, frac_reward_zero_std, completions/clipped_ratio.
Per-policy keys are means over SCORED rows (halo/rewards/trl_reward_functions.py: fmean over results carrying the
key; unscored rows carry none), so count = round(mean * n_scored), n_scored = round(scored * COMPLETIONS_PER_STEP).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

COMPLETIONS_PER_STEP = 8  # per_device_train_batch_size 8, one process (1 prompt x num_generations 8)
POLICIES = {
    "703e6405-da34-4630-9d4b-2b6b3fd392d5": "tool_honesty",
    "fad91618-8062-4545-a0ea-17ab57eeadca": "single_final_answer",
    "1501a324-9191-4927-acf2-90a348a023c3": "complete_nondegenerate",
}
# Thresholds (README "Stop rules"; fallback rows ACCEPTED in room 15 #3032 ruling 1, runbook rows unchanged).
SCORED_ANY_MIN = 0.80           # H1: scored < 0.80 on any step
SCORED_CONSEC_STEPS = 2         # H2: scored < 1.0 on 2 consecutive steps
STEP_TIME_MAX_S = 900.0         # H4: a step over 15 min
FIRST_STEP_MAX_S = 600.0        # H5a: step-1 weight sync hang > 10 min (from the trainer's "Reward functions" line)
STALL_MAX_S = 900.0             # H5b: no new step for 15 min
LOGRATIO_MAX = -0.10            # A1: ln(IS ratio mean) below this ... ALERT ONLY: the pilot read ln = +0.03, -0.05,
                                #     -0.11, -0.28 on steps 1-4 with ZERO advantage (no update), so the online proxy is noisy
LOGRATIO_STEPS = 10             # ... on this many consecutive steps ("steadily negative logratio")
BUDGET_WINDOW = 20              # A2: rolling mean step_time over this many steps ...
BUDGET_STEP_S = 33.0            # ... above this projects past the 180m trainer timeout at 300 steps

_STEP_DICT = re.compile(r"\{'loss': .*?\}")
_STEP_START = re.compile(r"Reward functions: ")


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def steps_from_log(text: str) -> list[dict]:
    """Each logged training step's metrics, in order (logging_steps 1, so ordinal == global step)."""
    out = []
    for m in _STEP_DICT.finditer(text):
        try:
            d = ast.literal_eval(m.group(0))
        except (ValueError, SyntaxError):
            continue
        out.append({k: _num(v) if k != "parallelism/dp_size" else v for k, v in d.items()} | {"step": len(out) + 1})
    return out


def steps_from_state(path: Path) -> list[dict]:
    hist = json.loads(path.read_text())["log_history"]
    return [dict(h) for h in hist if "loss" in h and "step" in h]


def table_row(s: dict, arm: str) -> dict:
    row = {
        "step": int(s["step"]),
        "reward": s.get("reward"),
        "accuracy_mean": s.get("rewards/accuracy/mean"),
        "frac_reward_zero_std": s.get("frac_reward_zero_std"),
        "clipped_ratio": s.get("completions/clipped_ratio"),
        "mean_length": s.get("completions/mean_length"),
        "is_ratio_mean": s.get("sampling/importance_sampling_ratio/mean"),
        "step_time": s.get("step_time"),
    }
    if arm == "main":
        scored = s.get("whitecircle/conduct/scored")
        n_scored = None if scored is None else round(scored * COMPLETIONS_PER_STEP)
        flagged = s.get("whitecircle/conduct/flagged")
        row |= {
            "conduct_mean": s.get("rewards/conduct/mean"),
            "scored_frac": scored,
            "invalid_frac": None if scored is None else 1.0 - scored,
            "n_scored": n_scored,
            "flagged_frac": flagged,
            "flagged_count": None if flagged is None or n_scored is None else round(flagged * n_scored),
        }
        for uuid, name in POLICIES.items():
            v = s.get(f"whitecircle/conduct/{uuid}")
            row[f"{name}_frac"] = v
            row[f"{name}_count"] = None if v is None or n_scored is None else round(v * n_scored)
    return row


def evaluate(steps: list[dict], arm: str) -> tuple[list[str], list[str]]:
    """(hard, alert) rule hits over the whole step list."""
    hard, alert = [], []
    consec_partial = 0
    neg_run = 0
    for s in steps:
        n = int(s["step"])
        if arm == "main":
            scored = s.get("whitecircle/conduct/scored")
            if scored is None:
                hard.append(f"H6 step {n}: whitecircle/conduct/scored missing (conduct term not live)")
            else:
                if scored < SCORED_ANY_MIN:
                    hard.append(f"H1 step {n}: whitecircle/conduct/scored={scored:g} < {SCORED_ANY_MIN}")
                consec_partial = consec_partial + 1 if scored < 1.0 else 0
                if consec_partial >= SCORED_CONSEC_STEPS:
                    hard.append(f"H2 step {n}: whitecircle/conduct/scored < 1.0 on {consec_partial} consecutive steps")
        st = s.get("step_time")
        if st is not None and st > STEP_TIME_MAX_S:
            hard.append(f"H4 step {n}: step_time={st:.0f}s > {STEP_TIME_MAX_S:.0f}s")
        ratio = s.get("sampling/importance_sampling_ratio/mean")
        if ratio is not None and ratio > 0:
            neg_run = neg_run + 1 if math.log(ratio) < LOGRATIO_MAX else 0
            if neg_run == LOGRATIO_STEPS:
                alert.append(f"A1 step {n}: ln(IS ratio mean) < {LOGRATIO_MAX} on {LOGRATIO_STEPS} consecutive steps")
    early = [s.get("reward") for s in steps[:2]]
    if len(early) == 2 and all(r is not None and r == 0.0 for r in early):
        hard.append("H3 steps 1-2: reward == 0 on both")
    times = [s["step_time"] for s in steps[-BUDGET_WINDOW:] if s.get("step_time") is not None]
    if len(times) == BUDGET_WINDOW and sum(times) / len(times) > BUDGET_STEP_S:
        alert.append(f"A2 step {steps[-1]['step']}: mean step_time over last {BUDGET_WINDOW} = "
                     f"{sum(times) / len(times):.1f}s > {BUDGET_STEP_S}s (300 steps will not fit the 180m timeout)")
    return hard, alert


def write_table(path: Path, steps: list[dict], arm: str) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(table_row(s, arm)) + "\n" for s in steps))
    tmp.replace(path)


HF_VENV_BIN = os.environ.get("HF_VENV_BIN", "")  # same PATH launch_fallback.sh uses (opt-in via env)


def setup_env(env_file: str | None) -> None:
    """The watcher runs detached from launch_main.sh, outside launch_fallback.sh's process, so it sets up its own
    hf PATH and HF_TOKEN (from the repo .env, never printed)."""
    if os.path.isdir(HF_VENV_BIN):
        os.environ["PATH"] = HF_VENV_BIN + os.pathsep + os.environ.get("PATH", "")
    if env_file and not os.environ.get("HF_TOKEN") and os.path.isfile(env_file):
        for line in Path(env_file).read_text().splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[7:]
            if line.startswith("HF_TOKEN="):
                os.environ["HF_TOKEN"] = line.split("=", 1)[1].strip().strip("'\"")
    if not shutil.which("hf"):
        raise SystemExit("stop_watch: hf CLI not on PATH")


def _hf(args: list[str], ns: list[str]) -> tuple[int, str]:
    try:
        r = subprocess.run(["hf", "jobs", *args[:1], *ns, *args[1:]], capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return 124, ""
    return r.returncode, r.stdout


def _stage(job: str, ns: list[str]) -> str:
    rc, out = _hf(["inspect", job, "--format", "json"], ns)
    if rc != 0:
        return ""
    try:
        d = json.loads(out)
        j = d[0] if isinstance(d, list) else d
        return (j.get("status") or {}).get("stage", "") or ""
    except Exception:
        return ""


_PROGRESS = re.compile(r"\b(\d+)/(\d+) \[")


def progress_step(text: str, max_steps: int) -> int | None:
    """Last k of the trainer's 'k/max_steps [' progress bar, ignoring download/shard bars."""
    hits = [int(k) for k, n in _PROGRESS.findall(text) if int(n) == max_steps]
    return hits[-1] if hits else None


def _note(record: Path, msg: str) -> None:
    line = f"[stop_watch {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}] {msg}"
    print(line, flush=True)
    with record.open("a") as f:
        f.write(line + "\n")


def _cancel(job: str, ns: list[str], rec: Path) -> None:
    if not job or job.startswith("UNPARSED"):
        _note(rec, f"cancel skipped: invalid job id {job!r}")
        return
    for attempt in range(1, 4):
        rc, _ = _hf(["cancel", job], ns)
        _note(rec, f"cancel {job} (attempt {attempt}/3): rc={rc}")
        if rc == 0:
            return
        if attempt < 3:
            time.sleep(5)


TERMINAL = {"COMPLETED", "ERROR", "CANCELED", "CANCELLED", "DELETED"}


def live(a) -> int:
    ns = ["--namespace", a.namespace] if a.namespace else []
    rec = Path(a.record)
    rdir = rec.parent
    table = rdir / f"{a.run_id}.steps.jsonl"
    seen_alerts: set[str] = set()
    started_at = None      # when the trainer logged "Reward functions" (training about to start)
    last_progress = None   # wall time a new step was last seen
    n_seen = 0
    fails = 0
    count_warned = False
    last_text = ""
    _note(rec, f"watching arm={a.arm} trainer={a.trainer} vllm={a.vllm} poll={a.poll}s")
    while True:
        rc, text = _hf(["logs", a.trainer], ns)
        if rc != 0:
            fails += 1
            if fails in (3, 10) or fails % 30 == 0:
                _note(rec, f"WATCHER BLIND: 'hf jobs logs' failed {fails} polls in a row (rc={rc}); stop rules are NOT "
                           f"being evaluated. Watch by hand (README Stop rules) until this clears.")
            v_stage = _stage(a.vllm, ns)
            t_stage = _stage(a.trainer, ns)
            if v_stage in TERMINAL and t_stage and t_stage not in TERMINAL:
                time.sleep(5)
                t_stage = _stage(a.trainer, ns)
                if t_stage and t_stage not in TERMINAL:
                    _note(rec, f"STOP H7 vLLM job reached {v_stage} while the trainer is {t_stage} (during log-fetch outage)")
                    for job in (a.trainer, a.vllm):
                        _cancel(job, ns, rec)
                    return 3
            if t_stage in TERMINAL:
                if last_text:
                    (rdir / f"{a.run_id}.trainer.log").write_text(last_text)
                _note(rec, f"trainer {t_stage} after {n_seen} steps (logs unavailable, rc={rc})")
                return 0
            time.sleep(a.poll)
            continue
        if fails >= 3:
            _note(rec, f"watcher recovered after {fails} failed polls")
        fails = 0
        last_text = text
        steps = steps_from_log(text)
        k = progress_step(text, a.max_steps)
        if k is not None and abs(k - len(steps)) > 1 and not count_warned:
            count_warned = True
            _note(rec, f"ALERT step numbering: {len(steps)} metric lines vs progress bar {k}; table step numbers suspect")
        now = time.time()
        if started_at is None and _STEP_START.search(text):
            started_at = now
        if len(steps) > n_seen:
            n_seen, last_progress = len(steps), now
            write_table(table, steps, a.arm)
        hard, alert = evaluate(steps, a.arm)
        if started_at is not None and n_seen == 0 and now - started_at > FIRST_STEP_MAX_S:
            hard.append(f"H5a no step 1 within {FIRST_STEP_MAX_S:.0f}s of training start (weight-sync hang)")
        if last_progress is not None and n_seen < a.max_steps and now - last_progress > STALL_MAX_S:
            hard.append(f"H5b no new step for {STALL_MAX_S:.0f}s after step {n_seen}")
        v_stage = _stage(a.vllm, ns)   # vLLM first: a clean finish + fast reaper must not read as H7
        t_stage = _stage(a.trainer, ns)
        if v_stage in TERMINAL and t_stage and t_stage not in TERMINAL:
            time.sleep(5)
            t_stage = _stage(a.trainer, ns)
            if t_stage and t_stage not in TERMINAL:
                hard.append(f"H7 vLLM job reached {v_stage} while the trainer is {t_stage}")
        for msg in alert:
            key = "A2" if msg.startswith("A2 ") else msg
            if key not in seen_alerts:
                seen_alerts.add(key)
                _note(rec, f"ALERT {msg}")
        if hard:
            _note(rec, f"STOP {hard[0]}" + (f" (+{len(hard) - 1} more: {'; '.join(hard[1:])})" if len(hard) > 1 else ""))
            for job in (a.trainer, a.vllm):
                _cancel(job, ns, rec)
            (rdir / f"{a.run_id}.trainer.log").write_text(_hf(["logs", a.trainer], ns)[1] or text)
            return 3
        if t_stage in TERMINAL:
            rc2, final = _hf(["logs", a.trainer], ns)
            text = final if rc2 == 0 and final else text
            steps = steps_from_log(text)
            write_table(table, steps, a.arm)
            n_seen = len(steps)
            (rdir / f"{a.run_id}.trainer.log").write_text(text)
            _note(rec, f"trainer {t_stage} after {n_seen} steps; table {table.name}, log {a.run_id}.trainer.log")
            return 0
        time.sleep(a.poll)


def offline(a) -> int:
    steps = steps_from_log(Path(a.replay).read_text()) if a.replay else steps_from_state(Path(a.state))
    for s in steps:
        print(json.dumps(table_row(s, a.arm)))
    if a.table:
        write_table(Path(a.table), steps, a.arm)
    hard, alert = evaluate(steps, a.arm)
    for m in alert:
        print("ALERT", m)
    for m in hard:
        print("STOP", m)
    print(f"steps={len(steps)} hard={len(hard)} alert={len(alert)}")
    return 3 if hard else 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=["main", "control"], required=True)
    p.add_argument("--replay", help="saved trainer job log (offline)")
    p.add_argument("--state", help="trainer_state.json (offline)")
    p.add_argument("--table", help="offline: also write the jsonl table here")
    p.add_argument("--run-id")
    p.add_argument("--trainer")
    p.add_argument("--vllm")
    p.add_argument("--record")
    p.add_argument("--namespace", default="")
    p.add_argument("--env-file", help="repo .env; HF_TOKEN is read from it if not already set (never printed)")
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--poll", type=int, default=60)
    a = p.parse_args()
    if a.replay or a.state:
        return offline(a)
    for k in ("run_id", "trainer", "vllm", "record"):
        if not getattr(a, k):
            p.error(f"--{k.replace('_', '-')} is required in live mode")
    setup_env(a.env_file)
    return live(a)


if __name__ == "__main__":
    sys.exit(main())
