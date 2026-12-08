"""JSON-only parsing of `hf jobs` output for the Tenth Man HF Jobs launcher (HALO-TENTHMAN-HFPORT-1).

No table greps anywhere (fallback-audit F1 lesson): every status, id and timestamp is read from `--json` output.
Shapes observed with huggingface_hub 2.5.0 (2026-12-03, read-only `hf jobs ps/inspect` on past halo jobs):
  inspect --json -> a JSON list of job dicts; stage at [0]["status"]["stage"]; "started_at" ISO-8601;
                    "finished_at"/"runtime" come back None, so job duration is NOT taken from HF.
  ps --json      -> a JSON list; there "status" is a plain string.
  run --detach --json -> UNVERIFIED at $0 (no submission made); a dict or a one-element list is accepted, keyed
                    "id" or "job_id". On a miss the launcher resolves the id by name with `ps --json`.
Stdlib only.

  python3 hfjobs_json.py id            < submit.json        print the job id (exit 1 if none)
  python3 hfjobs_json.py stage         < inspect.json       print the stage (CANCELLED folded into CANCELED)
  python3 hfjobs_json.py started-at    < inspect.json       print started_at as epoch seconds (exit 1 if unset)
  python3 hfjobs_json.py id-by-name N  < ps.json            newest job whose name label is N
  python3 hfjobs_json.py merge-budget --started-at E --times FILE|'' [--job1-min M] ...   (see budget())
  python3 hfjobs_json.py selftest                           parser checks on recorded shapes + negatives
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime

STAGES = {"SCHEDULING", "RUNNING", "COMPLETED", "CANCELED", "ERROR", "DELETED"}


def _load(raw: str):
    """First JSON value in raw (tolerates a trailing newline or hint line), else ValueError."""
    raw = raw.lstrip()
    if not raw:
        raise ValueError("empty output")
    val, _ = json.JSONDecoder().raw_decode(raw)
    return val


def _one(val) -> dict:
    if isinstance(val, list):
        if len(val) != 1 or not isinstance(val[0], dict):
            raise ValueError(f"expected one job, got a list of {len(val)}")
        return val[0]
    if isinstance(val, dict):
        return val
    raise ValueError(f"expected a job object, got {type(val).__name__}")


def job_id(raw: str) -> str:
    j = _one(_load(raw))
    jid = j.get("id") or j.get("job_id")
    if not isinstance(jid, str) or not jid.strip():
        raise ValueError("no id/job_id field")
    return jid.strip()


def stage(raw: str) -> str:
    j = _one(_load(raw))
    st = j.get("status")
    st = st.get("stage") if isinstance(st, dict) else st
    if not isinstance(st, str):
        raise ValueError("no status stage")
    st = st.strip().upper()
    st = "CANCELED" if st == "CANCELLED" else st
    if st not in STAGES:
        raise ValueError(f"unknown stage {st!r}")
    return st


def _epoch(iso: str) -> float:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def started_at(raw: str) -> int:
    s = _one(_load(raw)).get("started_at")
    if not isinstance(s, str):
        raise ValueError("started_at unset (job never started?)")
    return int(_epoch(s))


def id_by_name(raw: str, name: str) -> str:
    jobs = _load(raw)
    if not isinstance(jobs, list):
        raise ValueError("ps output is not a list")
    hits = [j for j in jobs if isinstance(j, dict) and
            ((j.get("labels") or {}).get("name") == name or j.get("name") == name)]
    if not hits:
        raise ValueError(f"no job named {name!r}")
    hits.sort(key=lambda j: j.get("created_at") or "")
    return job_id(json.dumps(hits[-1]))


def budget(started: int, times: dict | None, job1_min: float | None, ceiling_min: int, cap_min: int,
           floor_min: int, now: float) -> dict:
    """Job 2's HF timeout under the 3 GPU-hour ceiling across both jobs.

    Job 1's GPU minutes = its in-job end stamp minus HF's started_at (which includes the image pull), rounded up;
    a missing stamp fails closed. An explicit job1_min (the operator read it off the HF billing page) overrides.
    Job 2 gets min(cap, ceiling - job1); below the floor the launcher refuses to submit. `now` is unused."""
    if floor_min <= 5:
        raise ValueError(f"floor_min must be > 5, got {floor_min}")
    if job1_min is None:
        if not isinstance(times, dict) or "end" not in times:
            raise ValueError("job 1 end stamp missing: pass JOB1_GPU_MIN=<minutes from the HF billing page>")
        if times.get("rc") != 0:
            raise ValueError(f"job 1 wrapper exit rc={times.get('rc')}: no adapter to merge")
        elapsed = int(times["end"]) - started
        if elapsed < 0:
            raise ValueError(f"job 1 end stamp {times['end']} precedes started_at {started}; pass JOB1_GPU_MIN")
        job1_min = max(1, math.ceil(elapsed / 60))
    else:
        if not math.isfinite(job1_min) or job1_min <= 0:
            raise ValueError(f"job1_min must be finite and > 0, got {job1_min!r}")
    job1_min = math.ceil(job1_min)  # int minutes: hf takes "--timeout 80m", not "80.0m"
    remaining = ceiling_min - job1_min
    timeout = min(cap_min, remaining)
    if timeout < floor_min:
        raise ValueError(f"only {remaining} min left under the {ceiling_min}-min ceiling after job 1's "
                         f"{job1_min} min; job 2 needs >= {floor_min}")
    return {"job1_min": job1_min, "remaining_min": remaining, "timeout_min": timeout,
            "in_job_seconds": (timeout - 5) * 60}  # in-job backstop 5 min inside the HF timeout


def selftest() -> int:
    inspect = ('[{"id": "6b11992f9a452457e185ed63", "created_at": "2026-12-03T16:30:39.250000+00:00", '
               '"started_at": "2026-12-03T16:31:09.143000+00:00", "status": {"stage": "CANCELED", '
               '"ssh_url": "ssh://x@ssh.hf.jobs"}, "labels": {"name": "halo-trainer-x"}, "finished_at": null}]\n')
    ps = ('[{"id": "a1", "created_at": "2026-12-03T16:27:03+00:00", "status": "CANCELED", '
          '"labels": {"name": "tenthman-train-r1"}}, {"id": "b2", "created_at": "2026-12-03T17:00:00+00:00", '
          '"status": "RUNNING", "labels": {"name": "tenthman-train-r1"}}, {"id": "c3", "status": "RUNNING", '
          '"labels": {"name": "other"}}]')
    checks = [
        (job_id(inspect) == "6b11992f9a452457e185ed63", "id from inspect list"),
        (job_id('{"id": "abc"}') == "abc", "id from dict"),
        (job_id('{"job_id": "def"}') == "def", "job_id key"),
        (stage(inspect) == "CANCELED", "stage from status dict"),
        (stage('[{"status": "CANCELLED"}]') == "CANCELED", "CANCELLED folded"),
        (stage('[{"status": {"stage": "completed"}}]') == "COMPLETED", "case-folded"),
        (started_at(inspect) == 1796315469, "started_at epoch"),
        (id_by_name(ps, "tenthman-train-r1") == "b2", "newest by name"),
    ]
    for bad, fn in [("", job_id), ("Job started: 6b11", job_id), ('[{"id": ""}]', job_id), ("[]", job_id),
                    ('[{"id": 1}, {"id": 2}]', job_id), ('[{"status": {"stage": "WEIRD"}}]', stage),
                    ('[{"status": {}}]', stage), ('[{"started_at": null}]', started_at),
                    ("| ID | STATUS |\n| x | RUNNING |", stage)]:
        try:
            fn(bad)
            checks.append((False, f"accepted bad input {bad[:30]!r}"))
        except (ValueError, json.JSONDecodeError):
            checks.append((True, "rejected"))
    try:
        id_by_name(ps, "nope")
        checks.append((False, "id_by_name miss accepted"))
    except ValueError:
        checks.append((True, "rejected"))
    st = 1_000_000
    b = budget(st, {"start": st + 600, "end": st + 40 * 60, "rc": 0}, None, 180, 90, 30, st + 99999)
    checks.append((b["timeout_min"] == 90 and b["in_job_seconds"] == 85 * 60, "budget normal"))
    b = budget(st, {"start": st, "end": st + 120 * 60, "rc": 0}, None, 180, 90, 30, 0)
    checks.append((b["timeout_min"] == 60, "budget capped by ceiling"))
    for times, j1 in [({"start": st, "end": st + 160 * 60, "rc": 0}, None), ({"start": st}, None),
                      (None, None), ({"start": st, "end": st + 60, "rc": 124}, None), (None, 175)]:
        try:
            budget(st, times, j1, 180, 90, 30, 0)
            checks.append((False, f"budget accepted {times} {j1}"))
        except ValueError:
            checks.append((True, "rejected"))
    for times, j1, fl in [({"start": st, "end": st - 60, "rc": 0}, None, 30), (None, -50, 30), (None, float("inf"), 30),
                          (None, float("nan"), 30), (123, None, 30), (["end"], None, 30), (None, 40, 1)]:
        try:
            budget(st, times, j1, 180, 90, fl, 0)
            checks.append((False, f"budget accepted {times} {j1} floor={fl}"))
        except ValueError:
            checks.append((True, "rejected"))
    b = budget(st, None, 100.4, 180, 90, 30, 0)
    checks.append((b["timeout_min"] == 79 and isinstance(b["timeout_min"], int) and isinstance(b["in_job_seconds"], int)
                   and b["in_job_seconds"] == 74 * 60, "budget operator override, float minutes rounded up to int"))
    bad = [m for ok, m in checks if not ok]
    print(f"hfjobs_json selftest: {len(checks) - len(bad)}/{len(checks)} pass" + (f"; FAIL {bad}" if bad else ""))
    return 1 if bad else 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for c in ("id", "stage", "started-at", "selftest"):
        sub.add_parser(c)
    n = sub.add_parser("id-by-name")
    n.add_argument("name")
    b = sub.add_parser("merge-budget")
    b.add_argument("--started-at", type=int, required=True)
    b.add_argument("--times", default="", help="job 1's times.json (may be empty/missing)")
    b.add_argument("--job1-min", type=float, default=None)
    b.add_argument("--ceiling-min", type=int, default=180)
    b.add_argument("--cap-min", type=int, default=90)
    b.add_argument("--floor-min", type=int, default=30)
    a = p.parse_args()
    try:
        if a.cmd == "selftest":
            return selftest()
        if a.cmd == "merge-budget":
            times = None
            if a.times:
                try:
                    times = json.loads(open(a.times, encoding="utf-8").read())
                except (OSError, ValueError):
                    times = None
            out = budget(a.started_at, times, a.job1_min, a.ceiling_min, a.cap_min, a.floor_min, time.time())
            print(json.dumps(out))
            return 0
        raw = sys.stdin.read()
        fn = {"id": job_id, "stage": stage, "started-at": started_at}.get(a.cmd)
        print(fn(raw) if fn else id_by_name(raw, a.name))
        return 0
    except (ValueError, json.JSONDecodeError) as e:
        print(f"hfjobs_json {a.cmd}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
