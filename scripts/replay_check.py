"""Replay one recorded check (same criterion, query and contracts) with another batch size, and compare per contract.

    uv run scripts/replay_check.py data/runs/agent__gemini-3.5-flash-lite__v4/dev_run0.jsonl dev-A01 K1 --batch 5
    uv run scripts/replay_check.py ... --batch 5 --yes        # run it (costs API calls)

TODO step 5's batch decision without the outer model's wording as a second variable: the replay sees exactly the
chunks the recorded check showed (retrieved again by the same query; checked to be the same chunk_ids). Verdicts go
to {record dir}/{corpus}_run{n}_replay_b{batch}.jsonl (cache key run "{n}-replay"), so a replay can resume. Prints
agreement, errors, quotes not found, quotes that are in another contract, and per batch the number of calls and
cost. No labels are used here (scripts/diagnose_checks.py scores against them).
"""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from contract_qa import checks, db
from contract_qa.checks import DEFAULT_WORKERS, Checker
from contract_qa.gemini import DEFAULT_MODEL, GeminiClient
from contract_qa.tools import Tools


class Counting:
    """Wraps a client to count real calls (cached verdicts make none)."""

    def __init__(self, client):
        self.client, self.model, self.calls = client, client.model, 0

    def generate(self, contents, config):
        self.calls += 1
        return self.client.generate(contents, config)


def summary(verdicts: list[dict]) -> dict:
    n = {s: sum(v["status"] == s for v in verdicts) for s in ("yes", "no", "no_match", "error")}
    n["quotes_not_found"] = sum(v.get("quote_status") not in (None, "verified", "near") for v in verdicts)
    n["quote_in_other_contract"] = sum(bool(v.get("quote_in")) for v in verdicts)
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("record", type=Path)
    parser.add_argument("qid")
    parser.add_argument("check_id")
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    load_dotenv()

    rec = next(json.loads(line) for line in args.record.read_text(encoding="utf-8").splitlines()
               if line.strip() and json.loads(line)["qid"] == args.qid)
    check = rec["checks"][args.check_id]
    corpus = args.qid.split("-")[0]
    judged = [v for v in check["verdicts"] if v["status"] != "no_match"]
    n_calls = -(-len(judged) // args.batch)
    print(f"{args.qid} {args.check_id}: {check['criterion']!r} / {check['query']!r}; {len(judged)} contracts judged "
          f"(recorded at batch {rec.get('check_batch', 1)}; the question made {rec.get('check_calls')} check calls "
          f"in all); replay at batch {args.batch}: up to {n_calls} API calls")
    if not args.yes:
        print("Not started: pass --yes to run.")
        return

    cache = args.record.with_name(f"{corpus}_run{rec['run']}_replay_b{args.batch}.jsonl")
    client = Counting(GeminiClient(rec["model"] if rec.get("model") else DEFAULT_MODEL, sleep=args.sleep))
    with db.reader_conn(corpus) as conn:
        tools = Tools(conn, Checker(client, batch=args.batch, run=f"{rec['run']}-replay", cache_path=cache,
                                    workers=args.workers))
        tools.begin(args.qid, checks.SETTINGS[rec["agent_version"]])  # the recorded version's retrieval
        scope = [v["doc_id"] for v in check["verdicts"]]
        shown = {v["doc_id"]: v["chunk_ids"] for v in judged}
        settings = checks.SETTINGS[rec["agent_version"]]
        chunks = tools.top_chunks(check["query"], scope, k=settings.top_k, ranking=settings.ranking)
        assert {d: [c["chunk_id"] for c in cs] for d, cs in chunks.items()} == shown, "retrieval changed"
        tools.check_contracts(check["criterion"], check["query"], doc_ids=scope)
        state = tools.end()
    replay = {v["doc_id"]: v for v in state["checks"]["K1"]["verdicts"]}
    orig = {v["doc_id"]: v for v in check["verdicts"]}
    both = [d for d in orig if orig[d]["status"] in ("yes", "no") and replay[d]["status"] in ("yes", "no")]
    agree = sum(orig[d]["status"] == replay[d]["status"] for d in both)
    print(f"\nrecorded (batch {rec.get('check_batch', 1)}): {summary(list(orig.values()))}")
    print(f"replay   (batch {args.batch}): {summary(list(replay.values()))}")
    print(f"agreement on yes/no: {agree}/{len(both)}; replay calls made {client.calls}, "
          f"cost ${state['usage']['cost_usd']:.4f}, {state['usage']['input_tokens']} input tokens")
    for d in both:
        if orig[d]["status"] != replay[d]["status"]:
            print(f"  differs: {d[:70]}  recorded {orig[d]['status']}, replay {replay[d]['status']}")
    for d, v in replay.items():
        if v.get("quote_in"):
            print(f"  replay quote for {d[:50]} is in {v['quote_in']}")


if __name__ == "__main__":
    main()
