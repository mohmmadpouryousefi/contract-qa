"""Split a check-based answer's errors into search and reading (TODO step 6), against the dev labels.

    uv run scripts/diagnose_checks.py data/runs/agent__gemini-3.5-flash-lite__v4/dev_run0.jsonl dev-A01
    uv run scripts/diagnose_checks.py ... dev-A01 --replay data/runs/.../dev_run0_replay_b5.jsonl

For each contract of an A or C-set question's check verdicts: is it in the gold, did one of the chunks shown to the
judge overlap a gold span of the question's categories (the clause "reached" the model), and what did the judge say.
A missed gold contract is a search miss (its clause was never shown) or a reading miss (shown, judged no). Dev only:
this reads labels, so it is diagnosis, never part of a system. No API calls.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from contract_qa import cuad, db
from contract_qa import score as S

SPLIT = Path("data/processed/split.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("record", type=Path)
    parser.add_argument("qid")
    parser.add_argument("--replay", type=Path, help="a replay_check.py verdict file to score the same way")
    args = parser.parse_args()

    rec = next(json.loads(line) for line in args.record.read_text(encoding="utf-8").splitlines()
               if line.strip() and json.loads(line)["qid"] == args.qid)
    q = next(json.loads(line) for line in Path(f"data/questions/{args.qid.split('-')[0]}_v1.jsonl").read_text(
        encoding="utf-8").splitlines() if json.loads(line)["qid"] == args.qid)
    corpus = q["corpus"]
    ids = set(json.loads(SPLIT.read_text(encoding="utf-8"))[corpus])
    contracts = {c.doc_id: c for c in cuad.load_contracts() if c.doc_id in ids}
    gold = set(q["gold"].get("doc_ids") or q["meta"]["members"])  # C-count: the counted members
    with db.reader_conn(corpus) as conn:
        chunk_text = dict(conn.execute("SELECT chunk_id, text FROM chunks").fetchall())

    def reached(doc_id: str, chunk_ids: list[int]) -> bool:
        c = contracts[doc_id]
        spans = S.merge(cuad.gold_spans(c, q["categories"]))
        norm = cuad.normalized_text(c.txt_path)
        for cid in chunk_ids:
            for a, b in S.locate(chunk_text[cid], norm)[1]:
                if any(a < e and s < b for s, e in spans):
                    return True
        return False

    def table(name: str, verdicts: dict[str, dict]) -> None:
        rows = Counter()
        for doc_id, v in verdicts.items():
            g = "gold" if doc_id in gold else "not gold"
            r = "no chunk" if v["status"] == "no_match" else ("clause shown" if reached(doc_id, v["chunk_ids"])
                                                               else "clause not shown")
            rows[(g, r, v["status"])] += 1
        yes = {d for d, v in verdicts.items() if v["status"] == "yes"}
        tp = len(yes & gold)
        print(f"## {name}: {len(verdicts)} contracts, {len(gold)} gold; yes {len(yes)}, correct {tp}; "
              f"precision {tp / len(yes) if yes else 0:.2f}, recall {tp / len(gold):.2f}\n")
        print("| contract | clause | verdict | n |\n|---|---|---|---|")
        for (g, r, s), n in sorted(rows.items()):
            print(f"| {g} | {r} | {s} | {n} |")
        missed = [d for d in gold if verdicts.get(d, {}).get("status") != "yes"]
        search = sum(verdicts[d]["status"] == "no_match" or not reached(d, verdicts[d]["chunk_ids"])
                     for d in missed if d in verdicts)
        print(f"\nmissed gold contracts: {len(missed)} = search {search} (clause never shown) + reading "
              f"{len(missed) - search} (shown, judged no or failed)\n")

    for check_id, check in rec.get("checks", {}).items():
        table(f"{args.qid} {check_id} ({check['criterion'][:60]!r} / {check['query']!r})",
              {v["doc_id"]: v for v in check["verdicts"]})
    if args.replay:
        check = rec["checks"]["K1"]
        shown = {v["doc_id"]: v for v in check["verdicts"]}
        replay = {}
        for line in args.replay.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            doc_id = json.loads(entry["key"])[-1]
            v = entry["verdict"]
            replay[doc_id] = {"status": "error" if v["meets"] is None else "yes" if v["meets"] else "no",
                              "chunk_ids": shown[doc_id].get("chunk_ids", [])}
        for doc_id, v in shown.items():
            replay.setdefault(doc_id, v if v["status"] == "no_match" else {**v, "status": "error"})
        table(f"replay of K1 ({args.replay.name})", replay)


if __name__ == "__main__":
    main()
