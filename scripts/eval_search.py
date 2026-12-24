"""Measure clause search without the model: is the labelled clause in a contract's top 1, 3 and 5 chunks?

    uv run scripts/eval_search.py                         # committed keyword queries, match="any"
    uv run scripts/eval_search.py --set question          # the A question texts as queries
    uv run scripts/eval_search.py --match all --by-category

For every A category and every dev contract labelled Yes for it, search that contract alone (doc_ids=[it]) with the
category's query and check the top k chunks: a hit is a chunk that overlaps a CUAD clause span of the category (the
scorer's locate and gold spans). Contracts where no chunk matches count as misses. Pooled over (category, contract)
pairs, plus the mean over categories; --by-category prints each category.

No API calls. Dev only. CUAD labels are used here and only here: the agent, the tools and the database never import
or see them (this script is not part of the package).
"""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from contract_qa import cuad, db
from contract_qa import score as S
from contract_qa.questions import VERSION
from contract_qa.tools import Tools

SPLIT = Path("data/processed/split.json")
KS = (1, 3, 5)


def queries_for(set_name: str, path: Path) -> dict[str, str]:
    if set_name == "keywords":
        return json.loads(path.read_text(encoding="utf-8"))["queries"]
    questions = [json.loads(line) for line in Path(f"data/questions/dev_{VERSION}.jsonl").read_text().splitlines()]
    return {q["meta"]["category"]: q["text"] for q in questions if q["type"] == "A"}


def evaluate(tools: Tools, contracts: dict, dev: set[str], queries: dict[str, str], match: str) -> list[dict]:
    """One row per (category, Yes contract): the rank (1-based) of the first chunk overlapping the clause, or None."""
    rows = []
    for cat, query in queries.items():
        for doc_id in sorted(d for d in dev if contracts[d].labels[cat].answer == "Yes"):
            c = contracts[doc_id]
            gold = S.merge(cuad.gold_spans(c, [cat]))
            text = cuad.normalized_text(c.txt_path)
            r = tools.call("search_clauses", {"query": query, "doc_ids": [doc_id], "limit": max(KS), "match": match})
            if "error" in r:
                raise SystemExit(f"{cat}: {r['error']}")
            rank = None
            ids = [x["chunk_id"] for x in r["results"]]
            full = dict(tools.conn.execute("SELECT chunk_id, text FROM chunks WHERE chunk_id = ANY(%s)", [ids]))
            for i, cid in enumerate(ids, 1):
                _, spans = S.locate(full[cid], text)
                if any(S.inside(s, gold) > 0 for s in spans):
                    rank = i
                    break
            rows.append({"category": cat, "doc_id": doc_id, "rank": rank})
    return rows


def share(rows: list[dict], k: int) -> float:
    return sum(r["rank"] is not None and r["rank"] <= k for r in rows) / len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=["keywords", "question"], default="keywords")
    parser.add_argument("--queries", type=Path, default=Path("data/search/queries_v1.json"))
    parser.add_argument("--match", choices=["any", "all"], default="any")
    parser.add_argument("--by-category", action="store_true")
    args = parser.parse_args()
    load_dotenv()

    dev = set(json.loads(SPLIT.read_text(encoding="utf-8"))["dev"])
    contracts = {c.doc_id: c for c in cuad.load_contracts() if c.doc_id in dev}
    queries = queries_for(args.set, args.queries)
    with db.reader_conn("dev") as conn:
        rows = evaluate(Tools(conn), contracts, dev, queries, args.match)

    label = args.queries.stem if args.set == "keywords" else f"question texts ({VERSION})"
    print(f"Search on the dev corpus: queries {label}, match={args.match}; "
          f"{len(rows)} (category, contract) pairs over {len(queries)} categories\n")
    print("| | pairs | top 1 | top 3 | top 5 |\n|---|---|---|---|---|")
    by_cat = {cat: [r for r in rows if r["category"] == cat] for cat in queries}
    if args.by_category:
        for cat, rs in sorted(by_cat.items(), key=lambda kv: share(kv[1], 5)):
            print(f"| {cat} | {len(rs)} | " + " | ".join(f"{share(rs, k):.0%}" for k in KS) + " |")
    print(f"| **All, pooled** | {len(rows)} | " + " | ".join(f"**{share(rows, k):.0%}**" for k in KS) + " |")
    print("| Mean over categories | | " + " | ".join(
        f"{sum(share(rs, k) for rs in by_cat.values()) / len(by_cat):.0%}" for k in KS) + " |")
    weak = sorted(by_cat, key=lambda cat: share(by_cat[cat], 5))[:3]
    print("\nWeakest (top 5): " + ", ".join(f"{cat} {share(by_cat[cat], 5):.0%}" for cat in weak))


if __name__ == "__main__":
    main()
