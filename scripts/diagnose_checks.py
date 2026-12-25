"""Split a check-based answer's errors into search and reading (TODO step 6), against the dev labels.

    uv run scripts/diagnose_checks.py data/runs/agent__gemini-3.5-flash-lite__v4/dev_run0.jsonl dev-A01
    uv run scripts/diagnose_checks.py ... dev-A01 --replay data/runs/.../dev_run0_replay_b5.jsonl
    uv run scripts/diagnose_checks.py ... dev-A01,dev-A08 --replay ...    # and the totals over these questions

For each contract of an A or C-set question's check verdicts: is it in the gold, did one of the chunks shown to the
judge overlap a gold span of the question's categories (the clause "reached" the model), and what did the judge say.
A missed gold contract is a search miss (its clause was never shown), a reading miss (shown, judged no), or was not
covered by the check at all (a check on some contracts only). The last table does the same for the final answer, over
the checks it used. --wrong-yes lists the quotes of the yes verdicts outside the gold. --replay also compares a
replay_check.py file with the recorded K1: wrong yes answers before and after, and correct yes answers lost (a contract
in the gold that was yes and no longer is, whatever was gained elsewhere). Contracts a stopped replay never judged are
"not judged", not errors or lost answers; an incomplete question is said to be incomplete, gets no scores and is left
out of the totals. Dev only: this reads labels, so it is diagnosis, never part of a system. No API calls.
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
    parser.add_argument("qid", help="one question, or several joined by commas")
    parser.add_argument("--replay", type=Path, help="a replay_check.py verdict file to score the same way")
    parser.add_argument("--wrong-yes", action="store_true", help="list the quotes of yes verdicts outside the gold")
    args = parser.parse_args()
    changes = {qid: diagnose(args, qid) for qid in args.qid.split(",")}
    if args.replay and len(changes) > 1:
        print(totals(changes))


def totals(changes: dict[str, Counter | None]) -> str:
    """The replay's totals over the complete questions; None marks an incomplete one."""
    complete = [q for q, n in changes.items() if n is not None]
    incomplete = [q for q, n in changes.items() if n is None]
    lines = [f"## replay totals: {', '.join(complete) or 'no complete question'}", ""]
    if incomplete:
        lines.append(f"INCOMPLETE, left out of the totals: {', '.join(incomplete)}")
    if complete:
        lines.append(change_line(sum((changes[q] for q in complete), Counter())))
    return "\n".join(lines)


def change_line(n: Counter) -> str:
    return (f"replay against recorded K1: wrong yes {n['wrong_before']} -> {n['wrong_after']} ({n['wrong_removed']} "
            f"removed, {n['wrong_added']} added); correct yes {n['correct_before']} -> {n['correct_after']} "
            f"({n['lost']} lost, {n['gained']} gained)")


def compare(before: dict[str, dict], after: dict[str, dict], gold: set[str], ignore: set[str] = frozenset()) -> Counter:
    """Yes verdicts of a recorded check and its replay, against the gold. Counter keeps only positive counts, and a
    missing one reads 0."""
    old, new = ({d for d, v in x.items() if v["status"] == "yes"} - ignore for x in (before, after))
    return Counter(wrong_before=len(old - gold), wrong_after=len(new - gold), wrong_removed=len(old - new - gold),
                   wrong_added=len(new - old - gold), correct_before=len(old & gold), correct_after=len(new & gold),
                   lost=len((old - new) & gold), gained=len((new - old) & gold))


def replay_verdicts(path: Path, qid: str, recorded: dict[str, dict]) -> dict[str, dict]:
    """A replay file's verdicts for one question, as the recorded check's rows (same chunks). A contract the replay
    has no verdict for is "not_judged"; "error" is a call that was made and gave no valid verdict."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        key = json.loads(entry["key"])
        if key[1] != qid:
            continue
        v = entry["verdict"]
        out[key[-1]] = {"status": "error" if v["meets"] is None else "yes" if v["meets"] else "no",
                        "quote": v["quote"], "reason": v.get("reason"),
                        "chunk_ids": recorded[key[-1]].get("chunk_ids", [])}
    for doc_id, v in recorded.items():
        out.setdefault(doc_id, v if v["status"] == "no_match" else {
            "status": "not_judged", "chunk_ids": v.get("chunk_ids", [])})
    return out


def diagnose(args: argparse.Namespace, qid: str) -> Counter | None:
    """Print one question's tables; returns the replay's changes, or None if the replay is incomplete."""
    rec = next(json.loads(line) for line in args.record.read_text(encoding="utf-8").splitlines()
               if line.strip() and json.loads(line)["qid"] == qid)
    q = next(json.loads(line) for line in Path(f"data/questions/{qid.split('-')[0]}_v1.jsonl").read_text(
        encoding="utf-8").splitlines() if json.loads(line)["qid"] == qid)
    corpus = q["corpus"]
    ids = set(json.loads(SPLIT.read_text(encoding="utf-8"))[corpus])
    contracts = {c.doc_id: c for c in cuad.load_contracts() if c.doc_id in ids}
    gold = set(q["gold"].get("doc_ids") or q["meta"]["members"])  # C-count: the counted members
    ignore = set(q["gold"].get("ignore") or [])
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
        covered = [d for d in missed if d in verdicts]
        search = sum(verdicts[d]["status"] == "no_match" or not reached(d, verdicts[d]["chunk_ids"]) for d in covered)
        print(f"\nmissed gold contracts: {len(missed)} = search {search} (clause never shown) + reading "
              f"{len(covered) - search} (shown, judged no or failed) + not covered {len(missed) - len(covered)}")
        wrong = sorted(yes - gold - ignore)
        print(f"wrong yes: {len(wrong)}\n")
        if args.wrong_yes:
            for d in wrong:
                reason = verdicts[d].get("reason")
                print(f"- {d}: {verdicts[d].get('quote')!r}" + (f" ({reason})" if reason else ""))
            print()

    for check_id, check in rec.get("checks", {}).items():
        table(f"{qid} {check_id} ({check['criterion'][:60]!r} / {check['query']!r})",
              {v["doc_id"]: v for v in check["verdicts"]})
    finals = [t["args"].get("conditions") or [[k] for k in t["args"]["check_ids"]]  # check_ids: agent v6
              for t in rec["trace"] if t.get("tool") == "final_answer_from_checks" and not t.get("error")]
    if finals and len(finals[-1]) == 1:  # one condition: the union of its checks
        merged = {}
        for check_id in finals[-1][0]:
            for v in rec["checks"][check_id]["verdicts"]:
                old = merged.get(v["doc_id"])
                if old is None:
                    merged[v["doc_id"]] = dict(v)
                    continue
                chunk_ids = (old.get("chunk_ids") or []) + (v.get("chunk_ids") or [])
                merged[v["doc_id"]] = {**(old if old["status"] in ("yes", "no") and v["status"] != "yes" else v),
                                       "chunk_ids": chunk_ids}
        table(f"{qid} final answer, from {' or '.join(finals[-1][0])}", merged)
    if not args.replay:
        return Counter()
    recorded = {v["doc_id"]: v for v in rec["checks"]["K1"]["verdicts"]}
    new = replay_verdicts(args.replay, qid, recorded)
    unjudged = sum(v["status"] == "not_judged" for v in new.values())
    if unjudged:
        to_judge = sum(v["status"] != "no_match" for v in new.values())
        print(f"## {qid} replay of K1 ({args.replay.name}): INCOMPLETE\n\n{to_judge - unjudged} of {to_judge} contracts "
              f"judged, {unjudged} not judged; not scored and left out of the totals\n")
        return None
    table(f"{qid} replay of K1 ({args.replay.name})", new)
    n = compare(recorded, new, gold, ignore)
    print(change_line(n) + "\n")
    return n


if __name__ == "__main__":
    main()
