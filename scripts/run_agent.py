"""Run the agent on a question file and write records the scorer reads (score.score_run).

    uv run scripts/run_agent.py --run 1 --limit 5          # show what would run, then stop
    uv run scripts/run_agent.py --run 1 --limit 5 --yes    # run it
    uv run scripts/run_agent.py --smoke --yes              # the fixed 10-question dev smoke set, as run 0

Writes data/runs/agent__{model}__{version}/{corpus}_run{n}.jsonl, one record per line (--version defaults to
agent.AGENT_VERSION; v1 and v2 rerun with their own prompt and tools). Resumable: questions already in the file are
skipped. If the API still fails after its retries (e.g. a quota), the run stops without writing that question, so
running the same command again continues there. Each question costs one API call per model turn (at most
agent.MAX_STEPS), plus, from v3, the calls inside check_contracts (at most agent.max_check_calls), whose verdicts
are cached in {corpus}_run{n}_checks.jsonl so a resumed question doesn't pay twice. A check batch size other than
the default goes in the directory name (v3-b5). The dry run prints the worst-case cost. Only the question text is
sent to the model.

--max-cost USD stops the run, resumably and with exit code 1, at the first request after its total reached the limit.
The total includes what the run's files already cost (contract_qa.budget). When a run stops inside a question, the cost
of that question's own turns goes to {corpus}_run{n}_unsaved.jsonl, because it is in no record.

Before it starts (and in the dry run) it prints the API calls left today by the local count (scripts/quota.py), and warns
if the expected calls don't fit. The expected number is an estimate from the v4 and v5 smoke runs, not a limit.

Dev only until protocol step 4: the corpus comes from the question file, and a test file is refused without
--i-have-committed-the-decision-criteria.
"""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from contract_qa import agent, checks, db, usage_log
from contract_qa.budget import Budget, agent_run_cost
from contract_qa.checks import Checker
from contract_qa.gemini import DEFAULT_MODEL, GeminiClient
from contract_qa.questions import VERSION
from contract_qa.tools import Tools

SMOKE = Path("data/questions/smoke_dev_v1.json")
N_CONTRACTS = 100  # per corpus
# Model turns per question, for the estimate only: the means of v4-b5 and v5-b5 smoke run 0 were 4.1 (cross-contract)
# and 7.0 (one contract); v1 and v2, without checks, took 7 and 10 on A01.
TURNS_EST = {"checks": 5, "no_checks": 10, "one_contract": 7}


def expected_calls(question: dict, version: str, batch: int) -> int:
    """About how many API calls a question takes: its turns and, across contracts, one check per condition."""
    if question["type"] not in ("A", "C"):
        return TURNS_EST["one_contract"]
    if version not in agent.CHECK_VERSIONS:
        return TURNS_EST["no_checks"]
    return TURNS_EST["checks"] + len(question["categories"]) * -(-N_CONTRACTS // batch)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=Path(f"data/questions/dev_{VERSION}.jsonl"))
    parser.add_argument("--run", type=int)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--version", default=agent.AGENT_VERSION, choices=sorted(agent.SYSTEM_PROMPTS))
    parser.add_argument("--check-batch", type=int, default=checks.DEFAULT_BATCH,
                        help="contracts per check_contracts model call (from v3)")
    parser.add_argument("--check-workers", type=int, default=checks.DEFAULT_WORKERS,
                        help="check_contracts model calls in parallel (from v3); --sleep applies per worker")
    parser.add_argument("--limit", type=int, help="only the first N questions not yet done")
    parser.add_argument("--qids", nargs="+", help="only these questions")
    parser.add_argument("--smoke", type=Path, nargs="?", const=SMOKE, help="only the smoke set's questions, as run 0")
    parser.add_argument("--sleep", type=float, default=0.0, help="seconds between API calls (rate limits)")
    parser.add_argument("--max-cost", type=float, metavar="USD",
                        help="stop when the run's total, including what its files already cost, reaches this")
    parser.add_argument("--yes", action="store_true", help="start the run (costs API calls)")
    parser.add_argument("--i-have-committed-the-decision-criteria", dest="confirmed", action="store_true")
    args = parser.parse_args()
    load_dotenv()
    if args.smoke:
        if args.qids or (args.run not in (None, 0)):
            parser.error("--smoke is run 0 over the smoke set; don't combine it with --qids or another --run")
        args.qids, args.run = json.loads(args.smoke.read_text(encoding="utf-8"))["qids"], 0
    if args.run is None:
        parser.error("give --run N, or --smoke")

    questions = [json.loads(line) for line in args.questions.read_text(encoding="utf-8").splitlines()]
    corpora = {q["corpus"] for q in questions}
    if len(corpora) != 1:
        parser.error(f"one corpus per question file, got {sorted(corpora)}")
    corpus = corpora.pop()
    if corpus == "test" and not args.confirmed:
        parser.error("test questions run at protocol step 4, after the decision criteria are committed")

    uses_checks = args.version in agent.CHECK_VERSIONS
    tag = args.version + (f"-b{args.check_batch}" if uses_checks and args.check_batch != checks.DEFAULT_BATCH else "")
    out = Path(f"data/runs/agent__{args.model}__{tag}/{corpus}_run{args.run}.jsonl")
    done = set()
    if out.exists():
        done = {json.loads(line)["qid"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
    checks_path, unsaved = (out.with_name(f"{corpus}_run{args.run}_{x}.jsonl") for x in ("checks", "unsaved"))
    try:
        budget = Budget(args.model, args.max_cost, spent=agent_run_cost(out, checks_path, unsaved))
    except ValueError as e:
        parser.error(str(e))
    todo = [q for q in questions if q["qid"] not in done and (not args.qids or q["qid"] in args.qids)]
    if args.limit is not None:
        todo = todo[:args.limit]
    ceiling = agent.cost_ceiling_usd(args.model, version=args.version)
    max_calls = agent.MAX_STEPS + agent.max_check_calls(N_CONTRACTS, args.version, args.check_batch)
    print(f"{out}: {len(done)} done, {len(todo)} to run ({corpus} corpus, {args.model}, agent "
          f"{tag}); at most {len(todo) * max_calls} API calls"
          + (f", worst case ${len(todo) * ceiling:.2f} (${ceiling:.2f} per question)" if ceiling else ""))
    print(f"spent so far ${budget.spent:.4f}; "
          + (f"stops at ${budget.limit:.2f}" if budget.limit else "no cost limit (--max-cost)"))
    if todo:
        expected = sum(expected_calls(q, args.version, args.check_batch) for q in todo)
        print(f"expected: about {expected} API calls")
        try:
            print(usage_log.before_run(args.model, expected, at_most=len(todo) * max_calls))
        except ValueError as e:
            parser.error(str(e))
    if not todo or not args.yes:
        if todo:
            print("Not started: pass --yes to run.")
        return

    client = GeminiClient(args.model, sleep=args.sleep, budget=budget)
    out.parent.mkdir(parents=True, exist_ok=True)
    checker = Checker(client, batch=args.check_batch, run=args.run, workers=args.check_workers,
                      cache_path=checks_path) if uses_checks else None
    with db.reader_conn(corpus) as conn, out.open("a", encoding="utf-8") as f:
        tools = Tools(conn, checker)
        for i, q in enumerate(todo, 1):
            try:  # the model gets the text only: no qid, categories or gold (qid only keys the check cache)
                record = agent.answer(q["text"], client, tools, version=args.version, qid=q["qid"])
            except Exception as e:  # noqa: BLE001  the API still failing after retries: stop, resumable
                print(f"[{i}/{len(todo)}] {q['qid']} stopped: {type(e).__name__}: {e}")
                lost = budget.spent - agent_run_cost(out, checks_path, unsaved)
                if lost > 1e-7:  # this question's own turns: paid, but in no record
                    with unsaved.open("a", encoding="utf-8") as g:
                        g.write(json.dumps({"qid": q["qid"], "cost_usd": lost}) + "\n")
                print(f"run total ${budget.spent:.4f}; {i - 1} written. "
                      + (f"Cost limit reached: to resume from {q['qid']}, run again with a higher --max-cost."
                         if budget.reached else f"Run the same command again to resume from {q['qid']}."))
                raise SystemExit(1) from None
            record = {"qid": q["qid"], "run": args.run, **record}
            if uses_checks:
                record.update(check_batch=args.check_batch, check_workers=args.check_workers)
            f.write(json.dumps(record) + "\n")
            f.flush()
            cost = record["usage"]["cost_usd"] or 0.0
            print(f"[{i}/{len(todo)}] {q['qid']} {record['status']} {record['steps']} turns, "
                  f"{record['api_calls']} calls ${cost:.4f}"
                  + (f"  {record['problem']}" if record["problem"] else ""))
    print(f"run total ${budget.spent:.4f}")


if __name__ == "__main__":
    main()
