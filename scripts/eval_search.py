"""Measure clause search without the model: is the labelled clause in a contract's top k chunks?

    uv run scripts/eval_search.py                         # committed keyword queries, match="any", ts_rank
    uv run scripts/eval_search.py --set question          # the A question texts as queries
    uv run scripts/eval_search.py --set agent --run-file data/runs/agent__gemini-3.5-flash-lite__v4-b5/dev_run0.jsonl
    uv run scripts/eval_search.py --ranking bm25 --top-k 3,5,8,10
    uv run scripts/eval_search.py --match all --by-category

Query sets: "keywords" (the committed list), "question" (the 15 A question texts), "agent" (the K1 query of every
single-category check-based question in a run file, e.g. A01, A08, A14, C08: the words the agent itself searched
with). Rankings (match="any"): "ts_rank" (search_clauses' and check_contracts' up to v4) or "bm25" (bm25.py, v5),
both through Tools.ranked_chunks, the retrieval check_contracts uses. match="all" uses search_clauses with ts_rank.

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
KS = (3, 5, 8, 10)


def queries_for(set_name: str, path: Path, run_file: Path | None = None) -> dict[str, str]:
    questions = [json.loads(line) for line in Path(f"data/questions/dev_{VERSION}.jsonl").read_text().splitlines()]
    if set_name == "keywords":
        return json.loads(path.read_text(encoding="utf-8"))["queries"]
    if set_name == "question":
        return {q["meta"]["category"]: q["text"] for q in questions if q["type"] == "A"}
    if run_file is None:
        raise SystemExit("--set agent needs --run-file")
    by_qid = {q["qid"]: q for q in questions}
    out = {}
    for line in run_file.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        q = by_qid[r["qid"]]
        k1 = (r.get("checks") or {}).get("K1")
        if k1 and len(q["categories"]) == 1 and q["categories"][0] in cuad.YES_NO_CATEGORIES:
            out[q["categories"][0]] = k1["query"]
    return out


def evaluate(tools: Tools, contracts: dict, dev: set[str], queries: dict[str, str], match: str,
             ranking: str = "ts_rank", ks: tuple[int, ...] = KS) -> list[dict]:
    """One row per (category, Yes contract): the rank (1-based) of the first chunk overlapping the clause, or None."""
    rows = []
    for cat, query in queries.items():
        for doc_id in sorted(d for d in dev if contracts[d].labels[cat].answer == "Yes"):
            c = contracts[doc_id]
            gold = S.merge(cuad.gold_spans(c, [cat]))
            text = cuad.normalized_text(c.txt_path)
            if match == "any":
                ids = [x["chunk_id"] for x in tools.ranked_chunks(query, [doc_id], max(ks), ranking).get(doc_id, [])]
            else:
                r = tools.call("search_clauses", {"query": query, "doc_ids": [doc_id], "limit": max(ks),
                                                  "match": match})
                if "error" in r:
                    raise SystemExit(f"{cat}: {r['error']}")
                ids = [x["chunk_id"] for x in r["results"]]
            rank = None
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
    parser.add_argument("--set", choices=["keywords", "question", "agent"], default="keywords")
    parser.add_argument("--queries", type=Path, default=Path("data/search/queries_v1.json"))
    parser.add_argument("--run-file", type=Path, help="--set agent: the run whose K1 queries to use")
    parser.add_argument("--match", choices=["any", "all"], default="any")
    parser.add_argument("--ranking", choices=["ts_rank", "bm25"], default="ts_rank")
    parser.add_argument("--top-k", default=",".join(map(str, KS)), help="comma-separated k to report")
    parser.add_argument("--by-category", action="store_true")
    args = parser.parse_args()
    load_dotenv()

    dev = set(json.loads(SPLIT.read_text(encoding="utf-8"))["dev"])
    contracts = {c.doc_id: c for c in cuad.load_contracts() if c.doc_id in dev}
    ks = tuple(sorted(int(k) for k in args.top_k.split(",")))
    if args.match == "all" and args.ranking != "ts_rank":
        parser.error("match=all uses search_clauses, which ranks with ts_rank")
    queries = queries_for(args.set, args.queries, args.run_file)
    with db.reader_conn("dev") as conn:
        rows = evaluate(Tools(conn), contracts, dev, queries, args.match, args.ranking, ks)

    label = {"keywords": args.queries.stem, "question": f"question texts ({VERSION})",
             "agent": f"agent K1 queries from {args.run_file}"}[args.set]
    print(f"Search on the dev corpus: queries {label}, match={args.match}, ranking={args.ranking}; "
          f"{len(rows)} (category, contract) pairs over {len(queries)} categories\n")
    if args.set == "agent":
        for cat, query in queries.items():
            print(f"- {cat}: {query!r}")
        print()
    print("| | pairs | " + " | ".join(f"top {k}" for k in ks) + " |\n|---|---|" + "---|" * len(ks))
    by_cat = {cat: [r for r in rows if r["category"] == cat] for cat in queries}
    if args.by_category:
        for cat, rs in sorted(by_cat.items(), key=lambda kv: share(kv[1], 5)):
            print(f"| {cat} | {len(rs)} | " + " | ".join(f"{share(rs, k):.0%}" for k in ks) + " |")
    print(f"| **All, pooled** | {len(rows)} | " + " | ".join(f"**{share(rows, k):.0%}**" for k in ks) + " |")
    print("| Mean over categories | | " + " | ".join(
        f"{sum(share(rs, k) for rs in by_cat.values()) / len(by_cat):.0%}" for k in ks) + " |")
    k_weak = 5 if 5 in ks else ks[0]
    weak = sorted(by_cat, key=lambda cat: share(by_cat[cat], k_weak))[:3]
    print(f"\nWeakest (top {k_weak}): " + ", ".join(f"{cat} {share(by_cat[cat], k_weak):.0%}" for cat in weak))


if __name__ == "__main__":
    main()
