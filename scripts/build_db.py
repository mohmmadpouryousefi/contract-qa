"""Build the agent's database for one corpus: extracted fields, review flags and the clause table.

    docker compose up -d
    uv run scripts/build_db.py               # dev (contract_qa_dev); drops and rebuilds it
    uv run scripts/build_db.py --corpus test --i-have-committed-the-decision-criteria

No API calls. Inputs: the contract texts, the extractor's v2 run-1 extractions and the signal columns of its review
flags (scripts/download_data.py fetches them). CUAD labels never go in (see src/contract_qa/db.py). The test
database is built only at protocol step 4, like the test questions.
"""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from contract_qa import cuad, db

SPLIT = Path("data/processed/split.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", choices=db.CORPORA, default="dev")
    parser.add_argument("--i-have-committed-the-decision-criteria", dest="confirmed", action="store_true")
    args = parser.parse_args()
    if args.corpus == "test" and not args.confirmed:
        parser.error("the test database is built at protocol step 4, after the decision criteria are committed")
    load_dotenv()

    doc_ids = json.loads(SPLIT.read_text(encoding="utf-8"))[args.corpus]
    txt_paths = {c.doc_id: c.txt_path for c in cuad.load_contracts()}  # file paths only; no labels are used
    counts = db.build(args.corpus, doc_ids, txt_paths)
    print(f"{db.dbname(args.corpus)}: " + ", ".join(f"{n} {table}" for table, n in counts.items()))


if __name__ == "__main__":
    main()
