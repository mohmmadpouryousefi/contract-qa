"""Replay recorded checks (same criterion, query, contracts and chunks) with another batch size or check prompt, and
compare per contract.

    uv run scripts/replay_check.py data/runs/agent__gemini-3.5-flash-lite__v4/dev_run0.jsonl dev-A01 K1 --batch 5
    uv run scripts/replay_check.py data/runs/agent__gemini-3.5-flash-lite__v5-b5/dev_run0.jsonl \\
        dev-A01,dev-A08,dev-A14,dev-C08 K1 --batch 5 --check-version c3
    uv run scripts/replay_check.py ... --yes        # run it (costs API calls)

One thing changes at a time, without the outer model's wording as a second variable: the replay sees exactly the chunks
the recorded check showed. They are retrieved again with the recorded version's settings, and the script stops, before
any API call, if one chunk_id differs. That check also runs without --yes. Verdicts go to a new file next to the record,
{corpus}_run{n}_replay_b{batch}.jsonl, or {corpus}_run{n}_replay_{check version}_b{batch}.jsonl with --check-version
(cache key run "{n}-replay"). The same command resumes a stopped replay. Prints agreement, errors, quotes not found,
quotes that are in another contract, responses whose keys came in the schema's order, calls and cost. No labels are used
here (scripts/diagnose_checks.py --replay scores against them).
"""

import argparse
import json
import threading
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv

from contract_qa import checks, db
from contract_qa.checks import DEFAULT_WORKERS, CheckAPIError, Checker
from contract_qa.gemini import DEFAULT_MODEL, GeminiClient
from contract_qa.tools import Tools


class Counting:
    """Wraps a client to count real calls (cached verdicts make none) and the responses whose verdict keys came in
    the given order (c3 needs the quote written before the decision)."""

    def __init__(self, client, order: list[str]):
        self.client, self.model, self.order = client, client.model, order
        self.calls = self.in_order = 0
        self.lock = threading.Lock()

    def generate(self, contents, config):
        response = self.client.generate(contents, config)
        try:
            ordered = all(list(v) == self.order for v in json.loads(response.text)["verdicts"])
        except (TypeError, ValueError, KeyError):
            ordered = False
        with self.lock:
            self.calls += 1
            self.in_order += ordered
        return response


def summary(verdicts: list[dict]) -> dict:
    n = {s: sum(v["status"] == s for v in verdicts) for s in ("yes", "no", "no_match", "error")}
    n["quotes_not_found"] = sum(v.get("quote_status") not in (None, "verified", "near") for v in verdicts)
    n["quote_in_other_contract"] = sum(bool(v.get("quote_in")) for v in verdicts)
    return n


def same_chunks(tools: Tools, check: dict, settings: checks.Settings) -> dict[str, list[dict]]:
    """The chunks the recorded check showed, retrieved again; an error if any contract's chunk_ids differ."""
    shown = {v["doc_id"]: v["chunk_ids"] for v in check["verdicts"] if v["status"] != "no_match"}
    chunks = tools.top_chunks(check["query"], [v["doc_id"] for v in check["verdicts"]], k=settings.top_k,
                              ranking=settings.ranking)
    if {d: [c["chunk_id"] for c in cs] for d, cs in chunks.items()} != shown:
        raise SystemExit("the retrieval no longer gives the recorded chunks; nothing was sent")
    return chunks


def replay(tools: Tools, qid: str, check: dict, settings: checks.Settings) -> dict:
    """Judge a recorded check again under settings; returns the question state (its one check is K1)."""
    same_chunks(tools, check, settings)
    tools.begin(qid, settings)
    out = tools.check_contracts(check["criterion"], check["query"], doc_ids=[v["doc_id"] for v in check["verdicts"]])
    assert "error" not in out, out
    return tools.end()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("record", type=Path)
    parser.add_argument("qid", help="one question, or several joined by commas")
    parser.add_argument("check_id")
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--check-version", choices=sorted(checks.CHECK_PROMPTS),
                        help="judge with this check prompt (default: the recorded one)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    load_dotenv()

    records = {r["qid"]: r for r in map(json.loads, filter(str.strip, args.record.read_text(
        encoding="utf-8").splitlines()))}
    qids = args.qid.split(",")
    if unknown := [q for q in qids if q not in records]:
        parser.error(f"not in {args.record}: {unknown}")
    first = records[qids[0]]
    corpus = qids[0].split("-")[0]
    recorded = checks.SETTINGS[first["agent_version"]]
    settings = replace(recorded, check_version=args.check_version or recorded.check_version)
    system, schema = checks.CHECK_PROMPTS[settings.check_version]
    order = list(schema["properties"]["verdicts"]["items"]["properties"])

    with db.reader_conn(corpus) as conn:
        tools = Tools(conn)
        n_calls = chars = 0
        for qid in qids:
            check = records[qid]["checks"][args.check_id]
            chunks = same_chunks(tools, check, settings)
            calls = -(-len(chunks) // args.batch)
            n_calls += calls
            chars += sum(len(c["text"]) + 25 for cs in chunks.values() for c in cs) + calls * (len(system) + len(
                json.dumps(schema)) + len(check["criterion"]))
            print(f"{qid} {args.check_id}: {check['criterion'][:70]!r} / {check['query'][:70]!r}; {len(chunks)} "
                  f"contracts judged, same chunks as recorded; up to {calls} API calls")
        print(f"in all: up to {n_calls} API calls at batch {args.batch} (recorded at {first.get('check_batch', 1)}), "
              f"check version {settings.check_version} (recorded {recorded.check_version}), about {chars // 4} input "
              "tokens (4 characters per token)")
        if not args.yes:
            print("Not started: pass --yes to run.")
            return

        tag = f"{args.check_version}_" if args.check_version else ""
        cache = args.record.with_name(f"{corpus}_run{first['run']}_replay_{tag}b{args.batch}.jsonl")
        client = Counting(GeminiClient(first.get("model") or DEFAULT_MODEL, sleep=args.sleep), order)
        tools = Tools(conn, Checker(client, batch=args.batch, run=f"{first['run']}-replay", cache_path=cache,
                                    workers=args.workers))
        total = 0.0
        for qid in qids:
            check = records[qid]["checks"][args.check_id]
            try:
                state = replay(tools, qid, check, settings)
            except CheckAPIError as e:
                print(f"{qid} stopped: {e}\nThe finished verdicts are in {cache}. Run the same command again to resume.")
                raise SystemExit(1) from None
            total += state["usage"]["cost_usd"]
            report(qid, check, state, first.get("check_batch", 1), args.batch)
    print(f"\n{cache}: calls made {client.calls}, ${total:.4f} (with verdicts resumed from the file); responses with "
          f"the keys in order {order}: {client.in_order}/{client.calls}")


def report(qid: str, check: dict, state: dict, recorded_batch: int, batch: int) -> None:
    new = {v["doc_id"]: v for v in state["checks"]["K1"]["verdicts"]}
    orig = {v["doc_id"]: v for v in check["verdicts"]}
    both = [d for d in orig if orig[d]["status"] in ("yes", "no") and new[d]["status"] in ("yes", "no")]
    agree = sum(orig[d]["status"] == new[d]["status"] for d in both)
    print(f"\n{qid} recorded (batch {recorded_batch}): {summary(list(orig.values()))}")
    print(f"{qid} replay   (batch {batch}): {summary(list(new.values()))}")
    print(f"agreement on yes/no: {agree}/{len(both)}; cost ${state['usage']['cost_usd']:.4f}, "
          f"{state['usage']['input_tokens']:.0f} input and {state['usage']['output_tokens']:.0f} output tokens")
    for d in both:
        if orig[d]["status"] != new[d]["status"]:
            print(f"  differs: {d[:70]}  recorded {orig[d]['status']}, replay {new[d]['status']}")
    for d, v in new.items():
        if v.get("quote_in"):
            print(f"  replay quote for {d[:50]} is in {v['quote_in']}")


if __name__ == "__main__":
    main()
