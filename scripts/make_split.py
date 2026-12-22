"""Write the dev/test corpus split to data/processed/split.json. Deterministic; run from the project root."""

import json
from pathlib import Path

from contract_qa.cuad import load_contracts, load_extractor_split, read_text
from contract_qa.gold import facts_for
from contract_qa.split import make_split

OUT = Path("data/processed/split.json")


def main() -> None:
    contracts = load_contracts()
    facts = [facts_for(c) for c in contracts]
    extractor = load_extractor_split()
    if set(extractor) != {c.doc_id for c in contracts}:
        raise SystemExit("the extractor's gold.jsonl and the CUAD texts don't list the same 200 contracts")
    forced = {d for d, s in extractor.items() if s == "dev"}
    n_tokens = {c.doc_id: round(len(read_text(c.txt_path)) / 4) for c in contracts}  # the extractor's estimate
    split = make_split(facts, n_tokens, forced)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(split, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT}: {len(split['dev'])} dev, {len(split['test'])} test, imbalance {split['imbalance']}")
    for name, (d, t) in split["balance"].items():
        print(f"  {name:50s} dev {d:3d}  test {t:3d}")


if __name__ == "__main__":
    main()
