"""Ask the agent one question about the dev corpus, from the command line.

    uv run scripts/ask.py "Which law governs the agency agreement between MICOA and Stratton, Cheeseman & Walsh?"
    uv run scripts/ask.py --trace "..."      # also print every tool call

Costs API calls: one per model turn, at most agent.MAX_STEPS (15); agent.cost_ceiling_usd gives the worst case.
Needs GEMINI_API_KEY in .env and the dev database (docker compose up -d; uv run scripts/build_db.py).
"""

import argparse
import json

from dotenv import load_dotenv

from contract_qa import agent, db
from contract_qa.gemini import DEFAULT_MODEL, GeminiClient
from contract_qa.tools import Tools


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--trace", action="store_true", help="print every tool call")
    args = parser.parse_args()
    load_dotenv()

    with db.reader_conn("dev") as conn:
        try:
            record = agent.answer(args.question, GeminiClient(args.model), Tools(conn))
        except Exception as e:  # noqa: BLE001  the API failing after retries
            raise SystemExit(f"API failure: {type(e).__name__}: {e}") from None
    if args.trace:
        for t in record["trace"]:
            if t.get("no_call"):
                print(f"- (no tool call; finish reason {t['finish_reason']}) {t['text']}")
                continue
            print(f"- {t['tool']} {json.dumps(t.get('args', {}))}" + (f"  ERROR {t['error']}" if t.get("error") else ""))
    if record["status"] != "ok":
        print(f"No answer: {record['problem']}")
    else:
        print(json.dumps(record["final"]["answer"], indent=1))
        for c in record["final"]["citations"]:
            print(f"\n[{c['doc_id']}]\n  \"{c['quote']}\"")
    u = record["usage"]
    cost = f"${u['cost_usd']:.4f}" if u["cost_usd"] is not None else "cost unknown"
    print(f"\n{record['steps']} turns, {u['input_tokens']} in / {u['output_tokens']} out / "
          f"{u['thinking_tokens']} thinking tokens, {cost}, {u['wall_s']} s")


if __name__ == "__main__":
    main()
