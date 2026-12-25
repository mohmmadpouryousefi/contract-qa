"""Gemini calls made today, per model, and how many are left. Reads the local log only; makes no API calls.

    uv run scripts/quota.py

If counting started after the quota day began, the number left is unknown until the next reset. If the API reported a daily
quota error today, it is 0. The first run of this script starts the counting if nothing else has.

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
    usage_log.start_counting()
    now = datetime.now(UTC)
    try:
        log, limits = usage_log.read_log(), usage_log.daily_limits()
    except (ValueError, OSError) as e:
        parser.error(str(e))
    today = {e["model"] for e in log.entries if usage_log.quota_day(e["time"]) == usage_log.quota_day(now)}
    usage = [usage_log.usage_today(m, now, log) for m in sorted(today | set(limits))]

    print(f"Quota day {usage_log.quota_day(now)} (Los Angeles); times below are Vienna time\n")
    width = max(len("model"), *(len(u.model) for u in usage))
    print(f"{'model':<{width}}  calls  failed  limit")
    for u in usage:
        limit = "?" if u.limit is None else u.limit
        print(f"{u.model:<{width}}  {u.calls:>5}  {u.failed:>6}  {limit:>5}  {u.left_text}")

    print(f"\nNext reset: {usage_log.next_reset(now):%a %Y-%m-%d %H:%M}")
    errors = [(u.model, e) for u in usage for e in u.daily_errors]
    print("Daily quota errors today:" + ("" if errors else " none"))
    for model, e in errors:
        print(f"  {e['time'].astimezone(usage_log.LOCAL_TZ):%H:%M:%S}  {model}  {e['result']}  "
              + ", ".join(e["quota_ids"]))


if __name__ == "__main__":
    main()
