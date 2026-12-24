"""Run the agent on a question file and write records the scorer reads (score.score_run).

    uv run scripts/run_agent.py --run 1 --limit 5          # show what would run, then stop
    uv run scripts/run_agent.py --run 1 --limit 5 --yes    # run it
    uv run scripts/run_agent.py --smoke --yes              # the fixed 10-question dev smoke set, as run 0

Writes data/runs/agent__{model}__{prompt}/{corpus}_run{n}.jsonl, one record per line. Resumable: questions already
in the file are skipped. If the API still fails after its retries (e.g. a quota), the run stops without writing that
question, so running the same command again continues there. Each question costs one API call per model turn (at
most agent.MAX_STEPS); the dry run prints the worst-case cost. Only the question text is sent to the model.

Dev only until protocol step 4: the corpus comes from the question file, and a test file is refused without
--i-have-committed-the-decision-criteria.
"""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from contract_qa import agent, db
from contract_qa.gemini import DEFAULT_MODEL, GeminiClient
from contract_qa.questions import VERSION
from contract_qa.tools import Tools

SMOKE = Path("data/questions/smoke_dev_v1.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=Path(f"data/questions/dev_{VERSION}.jsonl"))
    parser.add_argument("--run", type=int)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, help="only the first N questions not yet done")
    parser.add_argument("--qids", nargs="+", help="only these questions")
    parser.add_argument("--smoke", type=Path, nargs="?", const=SMOKE, help="only the smoke set's questions, as run 0")
    parser.add_argument("--sleep", type=float, default=0.0, help="seconds between API calls (rate limits)")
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

    out = Path(f"data/runs/agent__{args.model}__{agent.AGENT_VERSION}/{corpus}_run{args.run}.jsonl")
    done = set()
    if out.exists():
        done = {json.loads(line)["qid"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [q for q in questions if q["qid"] not in done and (not args.qids or q["qid"] in args.qids)]
    if args.limit is not None:
        todo = todo[:args.limit]
    ceiling = agent.cost_ceiling_usd(args.model)
    print(f"{out}: {len(done)} done, {len(todo)} to run ({corpus} corpus, {args.model}, agent "
          f"{agent.AGENT_VERSION}); at most {len(todo) * agent.MAX_STEPS} API calls"
          + (f", worst case ${len(todo) * ceiling:.2f} (${ceiling:.2f} per question)" if ceiling else ""))
    if not todo or not args.yes:
        if todo:
            print("Not started: pass --yes to run.")
        return

    client = GeminiClient(args.model, sleep=args.sleep)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = 0.0
    with db.reader_conn(corpus) as conn, out.open("a", encoding="utf-8") as f:
        tools = Tools(conn)
        for i, q in enumerate(todo, 1):
            try:
                record = agent.answer(q["text"], client, tools)  # the text only: no qid, categories or gold
            except Exception as e:  # noqa: BLE001  the API still failing after retries: stop, resumable
                print(f"[{i}/{len(todo)}] {q['qid']} stopped: {type(e).__name__}: {str(e)[:300]}")
                print(f"total ${total:.4f}; {i - 1} written. Run the same command again to resume from {q['qid']}.")
                raise SystemExit(1) from None
            record = {"qid": q["qid"], "run": args.run, **record}
            f.write(json.dumps(record) + "\n")
            f.flush()
            cost = record["usage"]["cost_usd"] or 0.0
            total += cost
            print(f"[{i}/{len(todo)}] {q['qid']} {record['status']} {record['steps']} turns ${cost:.4f}"
                  + (f"  {record['problem']}" if record["problem"] else ""))
    print(f"total ${total:.4f}")


if __name__ == "__main__":
    main()
