"""A local count of Gemini requests, for the free tier's daily limit (scripts/quota.py and the run scripts).

GeminiClient records every request attempt, retries included, as one line of data/usage_log.jsonl (not committed):
UTC time, model, and the result: "ok", the HTTP error code, or the exception's name if no response came; for a quota
error also its quotaIds. No question or contract text is logged.

The count is local. It knows nothing of requests from before the log existed, from another copy of the repo or from
another tool on the same API key, so the real number of calls left can be lower. It counts failed attempts too, which
the API may not. Once the API itself reports a daily quota error, no calls are left that day, whatever the count says.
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
        entry = {"time": datetime.now(UTC).isoformat(timespec="milliseconds"), "model": model, "result": "ok"}
        if error is not None:
            entry["result"] = getattr(error, "code", None) or type(error).__name__
            if ids := quota_ids(error):
                entry["quota_ids"] = ids
        line = json.dumps(entry) + "\n"
        with _lock, LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line)
    except Exception as e:  # noqa: BLE001
        with contextlib.suppress(Exception):
            print(f"warning: API call not counted in {LOG_PATH}: {type(e).__name__}: {e}", file=sys.stderr)


def read_log() -> list[dict]:
    """The log's entries, "time" as an aware datetime. Unreadable lines (e.g. cut off by a crash) are skipped."""
    entries = []
    if not LOG_PATH.exists():
        return entries
    for line in LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            e = json.loads(line)
            entries.append({"model": e["model"], "result": e["result"], "quota_ids": e.get("quota_ids", []),
                            "time": datetime.fromisoformat(e["time"]).astimezone(UTC)})
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return entries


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

    @property
    def left(self) -> int | None:
        if self.daily_errors:
            return 0
        return None if self.limit is None else max(0, self.limit - self.calls)


def usage_today(model: str, now: datetime | None = None, entries: list[dict] | None = None) -> Usage:
    today = quota_day(now or datetime.now(UTC))
    mine = [e for e in (read_log() if entries is None else entries)
            if e["model"] == model and quota_day(e["time"]) == today]
    return Usage(model, daily_limits().get(model), len(mine), sum(e["result"] != "ok" for e in mine),
                 [e for e in mine if any("PerDay" in q for q in e["quota_ids"])])


def log_note(entries: list[dict], now: datetime) -> str | None:
    """A caution if the log can't cover the whole of today."""
    if not entries:
        return f"{LOG_PATH} has no entries: calls made today before counting started are not included"
    first = min(e["time"] for e in entries)
    if quota_day(first) == quota_day(now):
        return (f"the log starts today at {first.astimezone(LOCAL_TZ):%H:%M} Vienna time: earlier calls today are not "
                "included")
    return None


def before_run(model: str, expected: int, at_most: int | None = None, now: datetime | None = None) -> str:
    """What a run script prints before it starts: the calls left today, and a warning if the expected calls don't fit.
    at_most: the worst case, if it differs; not fitting that is only a note."""
    now = now or datetime.now(UTC)
    try:
        entries = read_log()
    except OSError as e:  # the log must not stop a run, and no count is better than a wrong one
        return f"API calls left today: unknown, {LOG_PATH} can't be read ({type(e).__name__}: {e})"
    u = usage_today(model, now, entries)
    reset = f"{next_reset(now):%a %H:%M} Vienna time"
    if u.left is None:
        lines = [f"API calls today: {u.calls}; no daily limit known for {model} (set {LIMITS_ENV})"]
    else:
        limit = "?" if u.limit is None else u.limit
        lines = [f"API calls left today: {u.left} of {limit} ({u.calls} made, local count); next reset {reset}"]
    if note := log_note(entries, now):
        lines.append(f"  note: {note}")
    if u.daily_errors:
        lines.append(f"  the API reported its daily quota as used up at "
                     f"{u.daily_errors[-1]['time'].astimezone(LOCAL_TZ):%H:%M} Vienna time")
    if u.left is not None and expected > u.left:
        lines.append(f"WARNING: about {expected} API calls expected, {u.left} left today: the run will probably stop on "
                     f"the daily quota. It can be resumed after the reset ({reset}).")
    elif u.left is not None and at_most is not None and at_most > u.left:
        lines.append(f"  the expected calls fit (about {expected}), the worst case ({at_most}) doesn't")
    return "\n".join(lines)
