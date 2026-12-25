"""Run the fields-only baseline (src/contract_qa/fields_only.py) and write records the scorer reads. No API calls.

    uv run scripts/run_fields_only.py            # dev, as run 1

Needs the corpus database (scripts/build_db.py). Writes data/runs/fields_only__{version}/{corpus}_run1.jsonl. It is
deterministic, so there is one run. An existing file is not rewritten; if the answers differ from it, the script fails.

Dev only until protocol step 4: --corpus test is refused without --i-have-committed-the-decision-criteria.
"""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from contract_qa import db, fields_only
from contract_qa.questions import VERSION as QUESTIONS_VERSION

RUN = 1


def without_time(record: dict) -> dict:
    return {**record, "usage": {k: v for k, v in record.get("usage", {}).items() if k != "wall_s"}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", choices=db.CORPORA, default="dev")
    parser.add_argument("--i-have-committed-the-decision-criteria", dest="confirmed", action="store_true")
    args = parser.parse_args()
    if args.corpus == "test" and not args.confirmed:
        parser.error("the test corpus runs at protocol step 4, after the decision criteria are committed")
    load_dotenv()

    questions = [json.loads(line) for line in Path(f"data/questions/{args.corpus}_{QUESTIONS_VERSION}.jsonl").read_text(
        encoding="utf-8").splitlines()]
    with db.reader_conn(args.corpus) as conn:
        records = [fields_only.record(conn, q, RUN) for q in questions]
    path = Path(f"data/runs/fields_only__{fields_only.VERSION}/{args.corpus}_run{RUN}.jsonl")
    if path.exists():
        old = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if [without_time(r) for r in old] != [without_time(r) for r in records]:
            raise SystemExit(f"{path} exists with different answers; committed outputs are never rewritten")
        print(f"{path}: unchanged")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    attempted = [q["qid"] for q, r in zip(questions, records) if r["status"] == "ok"]
    print(f"{path}: {len(attempted)} questions answered, {len(records) - len(attempted)} cannot_attempt\n"
          f"answered: {', '.join(attempted)}")


if __name__ == "__main__":
    main()
