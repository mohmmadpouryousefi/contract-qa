"""Generate the questions of one corpus to data/questions/<corpus>_<version>.jsonl. Run from the project root.

Test questions are generated only at protocol step 4, after the split, questions, gold derivation, scorer and
decision criteria are committed: pass --i-have-committed-the-decision-criteria to confirm. An existing file is
never overwritten with different content; change VERSION in questions.py instead.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from contract_qa.cuad import load_contracts
from contract_qa.gold import facts_for
from contract_qa.questions import VERSION, generate

SPLIT = Path("data/processed/split.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", choices=["dev", "test"], default="dev")
    parser.add_argument("--i-have-committed-the-decision-criteria", dest="confirmed", action="store_true")
    args = parser.parse_args()
    if args.corpus == "test" and not args.confirmed:
        raise SystemExit("test questions come at protocol step 4; see notes/plan.md")

    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    ids = set(split[args.corpus])
    facts = [facts_for(c) for c in load_contracts() if c.doc_id in ids]
    assert len(facts) == len(ids)
    questions = generate(args.corpus, facts)
    text = "".join(json.dumps(q.to_json(), ensure_ascii=False) + "\n" for q in questions)

    out = Path(f"data/questions/{args.corpus}_{VERSION}.jsonl")
    if out.exists() and out.read_text(encoding="utf-8") != text:
        raise SystemExit(f"{out} exists with different content; bump VERSION instead of overwriting the record")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}: {len(questions)} questions", dict(Counter(q.subtype for q in questions)))
    for f in facts:
        for note in f.notes:
            print(f"  label note {f.doc_id}: {note}")


if __name__ == "__main__":
    main()
