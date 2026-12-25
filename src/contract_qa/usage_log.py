"""A local count of Gemini requests, for the free tier's daily limit (scripts/quota.py and the run scripts).

GeminiClient records every request attempt, retries included, as one line of data/usage_log.jsonl (not committed):
UTC time, model, and the result: "ok", the HTTP error code, or the exception's name if no response came; for a quota
error also its quotaIds. No question or contract text is logged.

The log's first line records when counting started. If that is after the current quota day began, calls may have been made
before it, so the number left is unknown until the next reset. Once the API itself reports a daily quota error, no calls
are left that day, whatever the count says.

The count is local: it knows nothing of requests from another copy of the repo or another tool on the same API key, so the
real number left can be lower. It counts failed attempts too, which the API may not.
"""

import contextlib
import json
import os
import sys
import threading
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

LOG_PATH = Path("data/usage_log.jsonl")  # from the project root, like every path in this repo
QUOTA_TZ = ZoneInfo("America/Los_Angeles")  # Gemini's daily quotas reset at midnight Pacific time
LOCAL_TZ = ZoneInfo("Europe/Vienna")
DAILY_LIMITS = {"gemini-3.5-flash-lite": 500}  # requests per day, free tier
LIMITS_ENV = "GEMINI_DAILY_LIMITS"  # overrides, in the shell or .env: "gemini-3.5-flash-lite=1000,other-model=250"

COUNTING_STARTED = "counting_started"

_lock = threading.Lock()


def quota_ids(error: BaseException) -> list[str]:
    """The quotaIds a Gemini error names (a 429 can name several, e.g. per minute and per day)."""
    details = getattr(error, "details", None)
    if not isinstance(details, dict):
        return []
    inner = details.get("error", details)
    items = inner.get("details") if isinstance(inner, dict) else None
    ids = []
    for item in items if isinstance(items, list) else []:
        violations = item.get("violations") if isinstance(item, dict) else None
        for v in violations if isinstance(violations, list) else []:
            if isinstance(v, dict) and v.get("quotaId") and v["quotaId"] not in ids:
                ids.append(v["quotaId"])
    return ids


def record(model: str, error: BaseException | None = None) -> None:
    """Log one finished request attempt. Never raises: a run matters more than its log. Safe from several threads."""
    try:
        entry = {"time": _now(), "model": model, "result": "ok"}
        if error is not None:
            entry["result"] = getattr(error, "code", None) or type(error).__name__
            if ids := quota_ids(error):
                entry["quota_ids"] = ids
        line = json.dumps(entry) + "\n"
        with _lock:
            _start_if_new()
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(line)
    except Exception as e:  # noqa: BLE001
        _warn("API call not counted", e)


def start_counting() -> None:
    """Write the log's first line, with the time, if there is no log yet. Never raises, like record."""
    try:
        with _lock:
            _start_if_new()
    except Exception as e:  # noqa: BLE001
        _warn("counting not started", e)


def _start_if_new() -> None:
    if not LOG_PATH.exists() or not LOG_PATH.stat().st_size:
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": _now(), "event": COUNTING_STARTED}) + "\n")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _warn(what: str, e: Exception) -> None:
    with contextlib.suppress(Exception):
        print(f"warning: {what} in {LOG_PATH}: {type(e).__name__}: {e}", file=sys.stderr)


@dataclass
class Log:
    started: datetime | None  # when counting started: the log's earliest line; None without a log
    entries: list[dict]  # one per request attempt, "time" as an aware datetime


def read_log() -> Log:
    """Unreadable lines (e.g. cut off by a crash) are skipped."""
    started, entries = None, []
    if not LOG_PATH.exists():
        return Log(started, entries)
    for line in LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            e = json.loads(line)
            t = datetime.fromisoformat(e["time"]).astimezone(UTC)
            if e.get("event") != COUNTING_STARTED:
                entries.append({"model": e["model"], "result": e["result"], "quota_ids": e.get("quota_ids", []),
                                "time": t})
            started = t if started is None else min(started, t)
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return Log(started, entries)


def daily_limits() -> dict[str, int]:
    """model -> requests per day: DAILY_LIMITS with the overrides of LIMITS_ENV."""
    limits = dict(DAILY_LIMITS)
    for pair in filter(None, (p.strip() for p in os.environ.get(LIMITS_ENV, "").split(","))):
        model, _, n = pair.partition("=")
        if not model.strip() or not n.strip().isdecimal():
            raise ValueError(f"{LIMITS_ENV}: expected model=number, got {pair!r}")
        limits[model.strip()] = int(n)
    return limits


def quota_day(now: datetime) -> date:
    return now.astimezone(QUOTA_TZ).date()


def day_start(now: datetime) -> datetime:
    return datetime.combine(quota_day(now), time(), QUOTA_TZ)


def next_reset(now: datetime) -> datetime:
    """The next midnight in Los Angeles, in Vienna time (usually 09:00; 08:00 while only the US has summer time)."""
    return datetime.combine(quota_day(now) + timedelta(days=1), time(), QUOTA_TZ).astimezone(LOCAL_TZ)


@dataclass
class Usage:
    """One model's requests today."""
    model: str
    limit: int | None  # None: not known
    calls: int
    failed: int  # of the calls
    daily_errors: list[dict]  # the entries that report a daily quota
    started: datetime | None  # when counting started
    whole_day: bool  # counting started before the quota day did, so calls is the whole day's count

    @property
    def left(self) -> int | None:
        """None: unknown. The API's own daily quota error decides before any count."""
        if self.daily_errors:
            return 0
        if self.limit is None or not self.whole_day:
            return None
        return max(0, self.limit - self.calls)

    @property
    def left_text(self) -> str:
        if self.daily_errors:
            return f"left: 0 (daily quota error at {_hhmm(self.daily_errors[-1]['time'])})"
        if not self.whole_day:
            return ("left: unknown (counting has not started)" if self.started is None else
                    f"left: unknown (counting started at {_hhmm(self.started)})")
        if self.limit is None:
            return f"left: unknown (no daily limit known, set {LIMITS_ENV})"
        return f"left: {self.left}"


def _hhmm(t: datetime) -> str:
    return f"{t.astimezone(LOCAL_TZ):%H:%M}"


def usage_today(model: str, now: datetime | None = None, log: Log | None = None) -> Usage:
    now = now or datetime.now(UTC)
    log = log or read_log()
    mine = [e for e in log.entries if e["model"] == model and quota_day(e["time"]) == quota_day(now)]
    return Usage(model, daily_limits().get(model), len(mine), sum(e["result"] != "ok" for e in mine),
                 [e for e in mine if any("PerDay" in q for q in e["quota_ids"])],
                 log.started, log.started is not None and log.started <= day_start(now))


def before_run(model: str, expected: int, at_most: int | None = None, now: datetime | None = None) -> str:
    """What a run script prints before it starts: the calls left today, and a warning if that is unknown or the expected
    calls don't fit. at_most: the worst case, if it differs; not fitting that is only a note."""
    start_counting()
    now = now or datetime.now(UTC)
    try:
        log = read_log()
    except OSError as e:  # the log must not stop a run, and no count is better than a wrong one
        return f"WARNING: API calls today: left: unknown ({LOG_PATH} can't be read: {type(e).__name__}: {e})"
    u = usage_today(model, now, log)
    reset = f"{next_reset(now):%a %H:%M} Vienna time"
    limit = "?" if u.limit is None else u.limit
    lines = [("WARNING: " if u.left is None else "")
             + f"API calls today: {u.calls} counted, limit {limit}, {u.left_text}; next reset {reset}"]
    # Without the whole day's count, limit - calls is only the most that can be left.
    most = u.left if u.left is not None else None if u.limit is None else max(0, u.limit - u.calls)
    if most is not None and expected > most:
        lines.append(f"WARNING: about {expected} API calls expected, {'' if u.left is not None else 'at most '}{most} "
                     f"left today: the run will probably stop on the daily quota. It can be resumed after the reset "
                     f"({reset}).")
    elif u.left is not None and at_most is not None and at_most > u.left:
        lines.append(f"  the expected calls fit (about {expected}), the worst case ({at_most}) doesn't")
    return "\n".join(lines)
