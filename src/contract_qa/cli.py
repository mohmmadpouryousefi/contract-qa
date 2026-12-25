"""The contract-qa command: ask the agent one question about the dev corpus.

    uv run contract-qa "Which law governs the agency agreement between MICOA and Stratton, Cheeseman & Walsh?"
    uv run contract-qa --trace "..."      # also print every tool call

scripts/ask.py is the same command.

Costs API calls: one per model turn, at most agent.MAX_STEPS (15), plus from v3 the calls inside check_contracts
(at most agent.max_check_calls; nothing is cached here); agent.cost_ceiling_usd gives the worst case.
Needs GEMINI_API_KEY in .env and the dev database (docker compose up -d; uv run scripts/build_db.py).
"""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from contract_qa import agent, checks, db
from contract_qa.checks import Checker
from contract_qa.gemini import DEFAULT_MODEL, GeminiClient
from contract_qa.tools import Tools

CHECK_BATCH = 5  # as in the runs: same quality as 1 on dev-A01, a fifth of the requests (notes/agent.md)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--trace", action="store_true", help="print every tool call")
    parser.add_argument("--version", default=agent.AGENT_VERSION, choices=sorted(agent.SYSTEM_PROMPTS))
    parser.add_argument("--check-batch", type=int, default=CHECK_BATCH,
                        help=f"contracts per check_contracts model call (from v3; default {CHECK_BATCH})")
    parser.add_argument("--check-workers", type=int, default=checks.DEFAULT_WORKERS,
                        help="check_contracts model calls in parallel (from v3); --sleep applies per worker")
    parser.add_argument("--sleep", type=float, default=0.0, help="seconds between API calls (rate limits)")
    parser.add_argument("--save", type=Path, help="also write the whole record (every verdict) to this JSON file")
    args = parser.parse_args()
    load_dotenv()

    client = GeminiClient(args.model, sleep=args.sleep)
    checker = Checker(client, batch=args.check_batch, workers=args.check_workers) if args.version in agent.CHECK_VERSIONS else None
    with db.reader_conn("dev") as conn:
        try:
            record = agent.answer(args.question, client, Tools(conn, checker), version=args.version, qid="ask")
        except Exception as e:  # noqa: BLE001  the API failing after retries
            raise SystemExit(f"API failure: {type(e).__name__}: {e}") from None
    if args.trace:
        for t in record["trace"]:
            if t.get("no_call"):
                print(f"- (no tool call; finish reason {t['finish_reason']}) {t['text']}")
                continue
            print(f"- {t['tool']} {json.dumps(t.get('args', {}))}" + (f"  ERROR {t['error']}" if t.get("error") else ""))
        for check_id, c in record.get("checks", {}).items():
            n = {s: sum(v["status"] == s for v in c["verdicts"]) for s in ("yes", "no", "no_match", "error")}
            bad = sum(v.get("quote_status") not in (None, "verified", "near") for v in c["verdicts"])
            print(f"  {check_id} {c['criterion']!r} / {c['query']!r}: {n}, {bad} quotes not found")
    if record["status"] != "ok":
        print(f"No answer: {record['problem']}")
    else:
        print(json.dumps(record["final"]["answer"], indent=1))
        for c in record["final"]["citations"]:
            print(f"\n[{c['doc_id']}]\n  \"{c['quote']}\"")
    u = record["usage"]
    cost = f"${u['cost_usd']:.4f}" if u["cost_usd"] is not None else "cost unknown"
    if args.save:
        args.save.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"\n{record['steps']} turns, {record['api_calls']} API calls, {u['input_tokens']} in / {u['output_tokens']} out / "
          f"{u['thinking_tokens']} thinking tokens, {cost}, {u['wall_s']} s")

