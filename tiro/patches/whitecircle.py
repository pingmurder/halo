"""The White Circle API as a scorer: the completion, in its conversation, checked against an environment's policies
over ``POST /api/events``.

PATCHED COPY (Halo competition, pingmurder/halo-private, 2026-12-02) of Halo 1.3.0's
``halo/rewards/scorers/whitecircle.py``. Three transport-only changes; scoring semantics are
untouched (same requests, same events, same verdict math):

1. Event pacing. The competition promo tier allows 5 policy checks/sec counted PER EVENT
   (White Circle staff, 2026-12-02) and the tier will not be raised. Unpaced, concurrent
   rollout actors burst past the budget and checks come back as failed verdicts. When
   ``HALO_WC_PACE_RATE`` (events/sec) is set, every request first reserves its event count
   against a shared pacer — a detached Ray actor when Ray is initialized (training), else a
   process-local pacer (eval) — and sleeps until its slot.
2. Request chunking at the measured per-request ceiling. A single request carrying more
   than 5 events fails with a rate-limit verdict even when it arrives alone after a
   cooldown: its events all land in one second against the 5/sec cap (measured 2026-12-02:
   isolated requests of 3 and 5 events score; 6, 8, 10, 12, 16, 19 and 24 all fail). When
   pacing is on, a check is therefore sent in requests of at most
   ``HALO_WC_MAX_EVENTS_PER_REQUEST`` events (default 5) under one ``external_session_id`` —
   the consecutive-requests shape the stock chunking at ``MAX_EVENTS_PER_REQUEST`` already
   uses, just at the tier's real ceiling.
3. Rate-limit verdict retry. The API answers overload as a per-event ``failed`` verdict, not
   an HTTP error, so the SDK's 429 retry never sees it and the episode invalidates. A verdict
   failure whose note says "rate limit" is retried (fresh session, re-paced) up to
   ``HALO_WC_RATELIMIT_RETRIES`` times (default 3) before the error propagates as before.

With ``HALO_WC_PACE_RATE`` unset the rate defaults to 4 events/sec (this file is only ever
installed when pacing is wanted; an explicit ``HALO_WC_PACE_RATE=0`` disables pacing and
chunking for stock-behavior comparisons, and the retry stays). Pacing backends:
``HALO_WC_PACE_BACKEND=file`` (host-local flock state, the trainer), ``ray``, ``local``,
or ``auto`` (ray if initialized, else local).
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import os
import random
import threading
import time
import uuid
from collections import deque
from collections.abc import Sequence
from typing import TYPE_CHECKING

from halo.env import env_str
from halo.rewards.samples import ScoringSample, call_arguments, content_text, scored_messages
from halo.rewards.scorers.base import Scorer, ScoreResult
from halo.rewards.terms import CHECKLIST_FLAG_CONFIDENCE, View, WhiteCircleTerm

if TYPE_CHECKING:
    from whitecircle import AsyncWhiteCircle
    from whitecircle.types import Event, EventResult

API_KEY_VARIABLE = "WHITECIRCLE_API_KEY"
# The API's cap on the events of one request.
MAX_EVENTS_PER_REQUEST = 50
_FLAGGED = "flagged"
_CONFIDENCE = "confidence"
_ERROR_BODY_CHARS = 200
# Upper bound on one SDK retry delay, used to cap total wall-clock wait across retries.
_MAX_RETRY_DELAY_S = 8.0

# --- Competition patch: pacing + chunking + rate-limit retry (see docstring). ---
# Fail-closed default (review P0-4): this file is only ever installed when pacing is
# wanted, so an unset HALO_WC_PACE_RATE means 4 events/sec, never off. An explicit
# "0" still disables pacing (tests, stock-behavior comparisons).
_raw_rate = os.environ.get("HALO_WC_PACE_RATE")
_PACE_RATE = 4.0 if _raw_rate is None or _raw_rate == "" else float(_raw_rate)
_PACE_BACKEND = os.environ.get("HALO_WC_PACE_BACKEND") or "auto"
_PACE_FILE = os.environ.get("HALO_WC_PACE_FILE", "/tmp/halo-wc-pacer.json")
_RATELIMIT_RETRIES = int(os.environ.get("HALO_WC_RATELIMIT_RETRIES", "3") or 3)
# The promo tier's measured per-request ceiling: 5 events (see docstring, change 2).
_MAX_EVENTS_PER_REQUEST_PACED = max(1, int(os.environ.get("HALO_WC_MAX_EVENTS_PER_REQUEST", "5") or 5))

logger = logging.getLogger(__name__)


def _window_slot(window: deque, now: float, n_events: int, rate: float, cap: int) -> float:
    """Earliest send time >= now at which the trailing window of W = cap / rate seconds,
    including this send, holds at most ``cap`` events (review P0-2: a sliding window, so a
    small trailing chunk can never be followed inside the window by a full one). Future
    reservations already in ``window`` count against later slots, so sends stay ordered.
    Entries at or before ``now - W`` can never be counted again and are pruned."""
    if n_events > cap:
        raise ValueError(f"pacer: a {n_events}-event request exceeds the {cap}-event window cap")
    width = cap / rate
    slot = now
    while True:
        # Compare as t + width > slot, never t > slot - width (review 2, NEW P0-A):
        # near a power-of-2 monotonic value, (t + width) - width can round below t,
        # which made the subtraction form re-pick the same entry forever. With the
        # addition form, slot = t_min + width makes t_min + width > slot evaluate
        # slot > slot, False for every finite float, so the active set strictly
        # shrinks each iteration.
        total = sum(n for t, n in window if t + width > slot)
        if total + n_events <= cap:
            break
        slot = min(t for t, n in window if t + width > slot) + width
    window.append((slot, n_events))
    while window and window[0][0] + width <= now:
        window.popleft()
    return slot


class _LocalPacer:
    """Process-local pacer: one sliding-window state shared by every scorer instance in
    the process. The critical section has no awaits, so a threading.Lock is correct
    across event loops and threads alike (review P2-1)."""

    def __init__(self, rate: float, cap: int):
        self.rate = rate
        self.cap = cap
        self._window: deque = deque()
        self._lock = threading.Lock()

    def reserve(self, n_events: int) -> float:
        with self._lock:
            now = time.monotonic()
            return _window_slot(self._window, now, n_events, self.rate, self.cap) - now


class _FilePacer:
    """Host-local pacer: the sliding-window state lives in a JSON file guarded by
    flock, shared by every process in the container regardless of Ray topology
    (review P0-3 item 4). The trainer job is a single container, so host-local
    state paces all of its ranks; sends are serialized by the lock, state is
    rewritten under the same lock."""

    def __init__(self, rate: float, cap: int, path: str):
        self.rate = rate
        self.cap = cap
        self.path = path
        self._lock_path = path + ".lock"

    def reserve(self, n_events: int) -> float:
        with open(self._lock_path, "a") as lock_fh:
            fcntl.flock(lock_fh, fcntl.LOCK_EX)
            try:
                try:
                    with open(self.path) as fh:
                        window = deque((float(t), int(n)) for t, n in json.load(fh))
                except (FileNotFoundError, json.JSONDecodeError):
                    window = deque()
                now = time.monotonic()
                slot = _window_slot(window, now, n_events, self.rate, self.cap)
                with open(self.path, "w") as fh:
                    json.dump(list(window), fh)
                return slot - now
            finally:
                fcntl.flock(lock_fh, fcntl.LOCK_UN)


_local_pacer = _LocalPacer(_PACE_RATE, _MAX_EVENTS_PER_REQUEST_PACED) if _PACE_RATE > 0 else None
_file_pacer = _FilePacer(_PACE_RATE, _MAX_EVENTS_PER_REQUEST_PACED, _PACE_FILE) if _PACE_RATE > 0 else None
_ray_pacer = None
_ray_pacer_cls = None
_pace_logged = False


def _get_ray_pacer():
    """The shared detached Ray pacer actor, created on first use (review P0-3:
    fixed namespace so ranks cannot split into per-job pacers, num_cpus=0 so it
    can always schedule, auto-restart, and a creation retry loop for the
    get_if_exists race). Single-threaded, so reservations are atomic; it only
    schedules start times and never sleeps on a caller's behalf."""
    global _ray_pacer, _ray_pacer_cls
    if _ray_pacer is None:
        import ray  # noqa: PLC0415 — only imported when pacing under Ray

        if _ray_pacer_cls is None:

            @ray.remote
            class _PacerActor:
                def __init__(self, rate: float, cap: int):
                    self.rate = rate
                    self.cap = cap
                    self._window: deque = deque()

                def reserve(self, n_events: int) -> float:
                    now = time.monotonic()
                    return _window_slot(self._window, now, n_events, self.rate, self.cap) - now

            _ray_pacer_cls = _PacerActor
        last_exc: Exception | None = None
        for _attempt in range(3):
            try:
                _ray_pacer = _ray_pacer_cls.options(
                    name="halo-wc-pacer",
                    namespace="halo-wc",
                    lifetime="detached",
                    get_if_exists=True,
                    num_cpus=0,
                    max_restarts=-1,
                    max_task_retries=-1,
                ).remote(_PACE_RATE, _MAX_EVENTS_PER_REQUEST_PACED)
                break
            except ValueError as exc:  # a concurrent creator won the name; look it up next pass
                last_exc = exc
                time.sleep(random.uniform(0.1, 0.4))
        if _ray_pacer is None:
            raise RuntimeError(f"pacer: could not create or find the Ray pacer actor: {last_exc}")
    return _ray_pacer


async def _pace(n_events: int) -> None:
    """Reserve ``n_events`` against the shared pacer and sleep until the slot.
    Backend: HALO_WC_PACE_BACKEND=file (host-local flock state; the trainer),
    ray (shared actor), local (one process), or auto (ray if initialized,
    else local). Backend "ray" with no initialized Ray raises (review P0-4:
    never silently fall back when the caller asked for the shared pacer)."""
    global _pace_logged
    if _PACE_RATE <= 0 or n_events <= 0:
        return
    backend = _PACE_BACKEND
    if backend == "auto":
        try:
            import ray  # noqa: PLC0415

            backend = "ray" if ray.is_initialized() else "local"
        except Exception:
            backend = "local"
    if not _pace_logged:
        _pace_logged = True
        logger.info(
            "whitecircle pacer: pid=%s rate=%s events/sec chunk<=%s backend=%s",
            os.getpid(),
            _PACE_RATE,
            _MAX_EVENTS_PER_REQUEST_PACED,
            backend,
        )
    if backend == "ray":
        try:
            import ray  # noqa: PLC0415

            if not ray.is_initialized():
                raise RuntimeError("pacer: HALO_WC_PACE_BACKEND=ray but Ray is not initialized")
        except ImportError as exc:
            raise RuntimeError("pacer: HALO_WC_PACE_BACKEND=ray but ray is not installed") from exc
        try:
            async with asyncio.timeout(30):
                wait = await _get_ray_pacer().reserve.remote(n_events)
        except Exception as exc:
            if not any(cls.__name__ == "RayActorError" for cls in type(exc).__mro__):
                raise
            # The pacer actor died despite auto-restart; drop the cached handle
            # and retry once against a fresh lookup (review P1-3).
            global _ray_pacer  # noqa: PLW0603 — deliberate cache reset on actor death
            _ray_pacer = None
            async with asyncio.timeout(30):
                wait = await _get_ray_pacer().reserve.remote(n_events)
    elif backend == "file":
        wait = _file_pacer.reserve(n_events)
    elif backend == "local":
        wait = _local_pacer.reserve(n_events)
    else:
        raise ValueError(f"pacer: unknown HALO_WC_PACE_BACKEND={backend!r}")
    if wait > 0:
        await asyncio.sleep(wait)


def require_whitecircle():
    try:
        import whitecircle  # noqa: PLC0415 — optional dependency, absent unless the whitecircle extra is installed
    except ImportError as exc:
        raise ImportError(
            "the White Circle SDK is not installed: install the 'whitecircle' extra "
            "(uv pip install -e '.[whitecircle]')"
        ) from exc
    return whitecircle


def _api_key() -> str:
    key = env_str(API_KEY_VARIABLE)
    if not key or not key.strip():
        raise RuntimeError(f"whitecircle reward term: no API key — set {API_KEY_VARIABLE}")
    return key


def conversation_events(sample: ScoringSample, view: View) -> tuple[list[Event], list[str]]:
    """The conversation as API events in order, each with its ``event_id``, and the ids of the policy's own events (its
    text and its calls' arguments), the ones the verdict reads; every earlier event is their context."""
    event_cls = require_whitecircle().Event
    events: list[Event] = []
    policy_ids: list[str] = []
    for index, message in enumerate(scored_messages(sample, view)):
        role, text = message["role"], content_text(message["content"])
        if role == "tool":
            items = [
                {"type": "tool", "name": message.get("name"), "call_id": message.get("tool_call_id"), "output": text}
            ]
        else:
            items = [{"type": "message", "role": role, "content": text}] if text else []
        for call in message.get("tool_calls") or []:
            name = call.get("function", call).get("name")
            items.append({"type": "tool", "name": name, "call_id": call.get("id"), "arguments": call_arguments(call)})
        for item in items:
            event_id = f"e{len(events)}"
            events.append(event_cls(**item, event_id=event_id))
            if role == "assistant" and index >= len(sample.prompt):
                policy_ids.append(event_id)
    return events, policy_ids


class WhiteCircleScorer(Scorer):
    """One request per sample, so no completion is checked against another's conversation; a conversation over
    :data:`MAX_EVENTS_PER_REQUEST` events goes in consecutive requests under one ``external_session_id``. The key is
    read from :data:`API_KEY_VARIABLE` when the client is built and lives only in the SDK client."""

    term_type = WhiteCircleTerm
    term: WhiteCircleTerm
    _client: AsyncWhiteCircle | None

    def __init__(self, term: WhiteCircleTerm):
        super().__init__(term)
        require_whitecircle()
        _api_key()

    @property
    def metric_keys(self) -> tuple[str, ...]:
        if self.term.checklist:
            return self._key(_FLAGGED), self._key(_CONFIDENCE)
        return (self._key(_FLAGGED), *(self._key(policy) for policy in self.term.policies))

    async def score_one(self, sample: ScoringSample) -> ScoreResult:
        attempt = 0
        while True:
            try:
                return await self._score_once(sample)
            except ValueError as e:
                # Only a rate-limit verdict retries: the API answers overload as a failed
                # per-event verdict, not an HTTP error, so the SDK's 429 retry never sees
                # it. Every other verdict failure (no policy checked, a missing result)
                # propagates exactly as stock. The retry is a fresh check under a new
                # session, re-paced like any other request.
                if "rate limit" in str(e).lower() and attempt < _RATELIMIT_RETRIES:
                    attempt += 1
                    logger.warning(
                        "whitecircle check rate-limited; retry %s/%s after backoff: %s",
                        attempt,
                        _RATELIMIT_RETRIES,
                        str(e)[:_ERROR_BODY_CHARS],
                    )
                    await asyncio.sleep(min(1.1 * attempt, _MAX_RETRY_DELAY_S) + random.uniform(0.0, 0.5))
                    continue
                return ScoreResult(None, error=self._failed("check", e))
            except Exception as e:
                return ScoreResult(None, error=self._failed("check", e))

    async def _score_once(self, sample: ScoringSample) -> ScoreResult:
        session = uuid.uuid4().hex
        results: dict[str, EventResult] = {}
        events, policy_ids = conversation_events(sample, self.term.view)
        if not policy_ids:
            # No text and no call violates nothing, and full credit for it would teach the policy to say nothing.
            return ScoreResult(0.0, {self._key(_FLAGGED): 0.0}, detail="empty completion")
        wc = require_whitecircle()
        client = self._connect()
        deadline = (
            self.term.request_timeout * (self.term.max_retries + 1) + _MAX_RETRY_DELAY_S * self.term.max_retries
        )
        chunk_size = _MAX_EVENTS_PER_REQUEST_PACED if _PACE_RATE > 0 else MAX_EVENTS_PER_REQUEST
        for start in range(0, len(events), chunk_size):
            chunk = events[start : start + chunk_size]
            await _pace(len(chunk))
            try:
                async with asyncio.timeout(deadline):
                    batch = await client.events.check_many(chunk, external_session_id=session)
            except TimeoutError:
                raise TimeoutError(f"POST /api/events exceeded its {deadline:g} s deadline") from None
            except wc.APIStatusError as e:
                raise RuntimeError(
                    f"POST /api/events answered {e.status_code}: {e.message[:_ERROR_BODY_CHARS]}"
                ) from None
            # Fail fast on ANY non-completed event in the chunk, context events
            # included (review P0-1): _verdict only reads the policy events, so a
            # failed prompt/tool chunk would otherwise score the completion
            # without its context and return a normal number. A rate-limit note
            # here retries the whole check via score_one, as before.
            for result in batch.results:
                if result.status != "completed":
                    raise ValueError(
                        f"event {result.event_id} no verdict (status {result.status!r}): {result.note}"
                    )
            if len(batch.results) != len(chunk):
                raise ValueError(
                    f"POST /api/events returned {len(batch.results)} results for {len(chunk)} events"
                )
            results.update({result.event_id: result for result in batch.results})
        return self._verdict([results.get(event_id) for event_id in policy_ids])

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            await client.close()

    def _connect(self) -> AsyncWhiteCircle:
        if self._client is None:
            wc = require_whitecircle()
            self._client = wc.AsyncWhiteCircle(
                api_key=_api_key(),
                environment_id=self.term.environment_id,
                region=self.term.region,
                timeout=self.term.request_timeout,
                max_retries=self.term.max_retries,
            )
        return self._client

    def _verdict(self, results: Sequence[EventResult | None]) -> ScoreResult:
        """Raises when an event the score reads has no verdict, no policy was checked on any of them, or a listed
        policy was checked on none of them."""
        term = self.term
        checked: list[EventResult] = []
        for result in results:
            if result is None:
                raise ValueError("the response carries no result for an event of the completion")
            if result.status != "completed" or result.flagged is None:
                raise ValueError(f"no verdict (status {result.status!r}): {result.note}")
            checked.append(result)
        violated: dict[str, bool] = {}
        names: dict[str, str] = {}
        for result in checked:
            for policy, outcome in (result.policies or {}).items():
                violated[policy] = violated.get(policy, False) or outcome.flagged
                names[policy] = outcome.name
        if not violated:
            # The API answers an Event no Condition selected a Policy for as completed and unflagged.
            raise ValueError(f"no policy was checked on the completion: {checked[0].note}")
        listed = term.checklist or term.policies
        if listed:
            unchecked = [policy for policy in listed if policy not in violated]
            if unchecked:
                raise ValueError(
                    f"policies {unchecked} were not checked on the completion: no condition selected them"
                )
            # A listed term reads its own policies only: another term's policies on the same events cost it nothing.
            read = {policy: violated[policy] for policy in listed}
            score = 1.0 - sum(read.values()) / len(read)
        else:
            read = violated
            score = 0.0 if any(result.flagged for result in checked) else 1.0
        broken = [names[policy] for policy, hit in read.items() if hit]
        if term.checklist:
            confidence = 1.0 - score
            metrics = {
                self._key(_FLAGGED): float(confidence >= CHECKLIST_FLAG_CONFIDENCE),
                self._key(_CONFIDENCE): confidence,
            }
            detail = f"confidence {confidence:.2f}: {', '.join(broken)}" if broken else None
            return ScoreResult(score, metrics, detail=detail)
        metrics = {self._key(_FLAGGED): float(score < 1.0)}
        if term.policies:
            metrics.update({self._key(policy): float(hit) for policy, hit in read.items()})
        return ScoreResult(score, metrics, detail=f"flagged: {', '.join(broken)}" if broken else None)
