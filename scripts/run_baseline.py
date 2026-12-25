"""Run the long-context per-contract baseline (src/contract_qa/baseline.py) and write records the scorer reads.

    uv run scripts/run_baseline.py --run 1 --limit 3          # estimate for the first 3 contracts, then stop
    uv run scripts/run_baseline.py --run 1 --limit 3 --yes    # run them (a test before the whole corpus)
    uv run scripts/run_baseline.py --run 1 --yes              # every remaining contract of the corpus

One API call per contract, full text. Verdicts are cached in
data/runs/baseline__{model}__{version}/{corpus}_contracts_run{n}.jsonl (resumable: done contracts are skipped; if the
API still fails after its retries the run stops without writing that contract, and the same command continues).
When every contract of the corpus has a verdict, the question records are written to {corpus}_run{n}.jsonl: A and C
questions answered by combining the verdicts, B and D as "cannot_attempt". Each question's usage is its share of the
whole pass (pass cost / A and C questions); the whole pass is in "pass_usage".

--max-cost USD stops the run, resumably and with exit code 1, at the first contract after its total reached the limit.
The total includes the contracts already in the run's file.

Before it starts (and in the dry run) it prints the API calls left today by the local count (scripts/quota.py), and warns
if one call per remaining contract doesn't fit.

Dev only until protocol step 4: --corpus test is refused without --i-have-committed-the-decision-criteria.
"""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from contract_qa import baseline, cuad, usage_log
from contract_qa.budget import Budget, contracts_cost
from contract_qa.gemini import DEFAULT_MODEL, GeminiClient
from contract_qa.questions import VERSION as QUESTIONS_VERSION

SPLIT = Path("data/processed/split.json")
OUTPUT_TOKENS_EST = 2000  # per contract, for the estimate only (18 items with quotes)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if path.exists() else []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--corpus", choices=["dev", "test"], default="dev")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, help="only the first N contracts not yet done")
    parser.add_argument("--sleep", type=float, default=0.0, help="seconds between API calls (rate limits)")
    parser.add_argument("--max-cost", type=float, metavar="USD",
                        help="stop when the run's total, including what its file already cost, reaches this")
    parser.add_argument("--yes", action="store_true", help="start the run (costs API calls)")
    parser.add_argument("--i-have-committed-the-decision-criteria", dest="confirmed", action="store_true")
    args = parser.parse_args()
    if args.corpus == "test" and not args.confirmed:
        parser.error("the test corpus runs at protocol step 4, after the decision criteria are committed")
    load_dotenv()

    doc_ids = sorted(json.loads(SPLIT.read_text(encoding="utf-8"))[args.corpus])
    paths = {c.doc_id: c.txt_path for c in cuad.load_contracts() if c.doc_id in set(doc_ids)}  # paths only
    out_dir = Path(f"data/runs/baseline__{args.model}__{baseline.VERSION}")
    cache_path = out_dir / f"{args.corpus}_contracts_run{args.run}.jsonl"
    try:
        budget = Budget(args.model, args.max_cost, spent=contracts_cost(cache_path))
    except ValueError as e:
        parser.error(str(e))
    done = {r["doc_id"] for r in read_jsonl(cache_path)}
    todo = [d for d in doc_ids if d not in done]
    if args.limit is not None:
        todo = todo[:args.limit]

    input_est = sum(len(cuad.read_text(paths[d])) / 4 for d in todo)
    est = (input_est * 0.30 + len(todo) * OUTPUT_TOKENS_EST * 2.50) / 1e6  # flash-lite prices (pricing.py)
    print(f"{cache_path}: {len(done)} of {len(doc_ids)} contracts done, {len(todo)} to run: {len(todo)} API calls, "
          f"about {input_est:,.0f} input tokens, est. ${est:.2f} (assumes {OUTPUT_TOKENS_EST} output tokens each)")
    print(f"spent so far ${budget.spent:.4f}; "
          + (f"stops at ${budget.limit:.2f}" if budget.limit else "no cost limit (--max-cost)"))
    if todo:
        try:
            print(usage_log.before_run(args.model, len(todo)))
        except ValueError as e:
            parser.error(str(e))

    if todo and args.yes:
        client = GeminiClient(args.model, sleep=args.sleep, budget=budget)
        out_dir.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a", encoding="utf-8") as f:
            for i, doc_id in enumerate(todo, 1):
                text = cuad.read_text(paths[doc_id])
                try:
                    r = baseline.read_contract(client, text)
                except Exception as e:  # noqa: BLE001  the API still failing after retries: stop, resumable
                    raise SystemExit(f"[{i}/{len(todo)}] {doc_id} stopped: {type(e).__name__}: {e}\n"
                                     f"run total ${budget.spent:.4f}. "
                                     + ("Cost limit reached: to continue, run again with a higher --max-cost."
                                        if budget.reached else "Run the same command again to continue.")) from None
                checks = baseline.check_quotes(r["verdicts"], text) if r["verdicts"] else {}
                record = {"doc_id": doc_id, "run": args.run, "model": args.model,
                          "baseline_version": baseline.VERSION, **r, "quote_status": checks}
                f.write(json.dumps(record) + "\n")
                f.flush()
                failed = sum(s not in ("verified", "near") for s in checks.values())
                cost = r["usage"]["cost_usd"] or 0.0
                print(f"[{i}/{len(todo)}] {doc_id[:60]} {r['status']} {len(checks)} claimed, {failed} quotes not "
                      f"found, ${cost:.4f}" + (f"  {r['problem']}" if r["problem"] else ""))
    elif todo:
        print("Not started: pass --yes to run.")

    cache = read_jsonl(cache_path)
    if cache:
        checks = [s for r in cache for s in r["quote_status"].values()]
        print(f"cache: {len(cache)} contracts, {sum(r['status'] != 'ok' for r in cache)} failed, "
              f"${sum(r['usage']['cost_usd'] or 0 for r in cache):.4f}; quotes {len(checks)}, not found "
              f"{sum(s not in ('verified', 'near') for s in checks)}")
    if {r["doc_id"] for r in cache} != set(doc_ids):
        print("Question records are written once every contract of the corpus is done.")
        return
    questions = read_jsonl(Path(f"data/questions/{args.corpus}_{QUESTIONS_VERSION}.jsonl"))
    records = baseline.question_records(questions, cache, args.run, args.model)
    path = out_dir / f"{args.corpus}_run{args.run}.jsonl"
    text = "".join(json.dumps(r) + "\n" for r in records)
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise SystemExit(f"{path} exists with different content; committed outputs are never rewritten")
    path.write_text(text, encoding="utf-8")
    print(f"{path}: {sum(r['status'] == 'ok' for r in records)} questions answered, "
          f"{sum(r['status'] == 'cannot_attempt' for r in records)} cannot_attempt")


if __name__ == "__main__":
    main()
