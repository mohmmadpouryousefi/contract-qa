"""Gemini calls made today, per model, and how many are left. Reads the local log only; makes no API calls.

    uv run scripts/quota.py

The day is the API's quota day, from midnight to midnight in Los Angeles. The log (data/usage_log.jsonl) has one line per
request attempt; what it can't know is in src/contract_qa/usage_log.py. The daily limits are in usage_log.DAILY_LIMITS;
to override them, set GEMINI_DAILY_LIMITS="model=number,..." in the shell or .env.
"""

import argparse
from datetime import UTC, datetime

from dotenv import load_dotenv

from contract_qa import usage_log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    load_dotenv()
    now = datetime.now(UTC)
    entries = usage_log.read_log()
    try:
        limits = usage_log.daily_limits()
    except ValueError as e:
        parser.error(str(e))
    today = {e["model"] for e in entries if usage_log.quota_day(e["time"]) == usage_log.quota_day(now)}
    usage = [usage_log.usage_today(m, now, entries) for m in sorted(today | set(limits))]

    print(f"Quota day {usage_log.quota_day(now)} (Los Angeles)\n")
    width = max(len("model"), *(len(u.model) for u in usage))
    print(f"{'model':<{width}}  calls  failed  limit  left")
    for u in usage:
        limit, left = ("?" if x is None else x for x in (u.limit, u.left))
        print(f"{u.model:<{width}}  {u.calls:>5}  {u.failed:>6}  {limit:>5}  {left:>4}")

    print(f"\nNext reset: {usage_log.next_reset(now):%a %Y-%m-%d %H:%M} Vienna time")
    errors = [(u.model, e) for u in usage for e in u.daily_errors]
    print("Daily quota errors today:" + ("" if errors else " none"))
    for model, e in errors:
        print(f"  {e['time'].astimezone(usage_log.LOCAL_TZ):%H:%M:%S} Vienna time  {model}  {e['result']}  "
              + ", ".join(e["quota_ids"]))
    if note := usage_log.log_note(entries, now):
        print(f"Note: {note}.")


if __name__ == "__main__":
    main()
