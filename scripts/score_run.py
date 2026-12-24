"""Score run files with the frozen scorer: per question, per question type (never pooled), calls and cost.

    uv run scripts/score_run.py data/runs/agent__gemini-3.5-flash-lite__v1/dev_run0.jsonl \\
                                data/runs/agent__gemini-3.5-flash-lite__v2/dev_run0.jsonl
    uv run scripts/score_run.py --all data/runs/.../dev_run1.jsonl    # missing questions count as errors

By default each file is scored on the questions it has records for (a smoke run covers a few); --all scores it on
every question of its question file, so a missing record counts as an error, as in score.score_run. No API calls.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from contract_qa import cuad
from contract_qa import score as S
from contract_qa.questions import VERSION

SPLIT = Path("data/processed/split.json")


def headline(row) -> str:
    """The question type's own metric: F1 for sets, correct for the rest."""
    if row.group in ("A", "C-set"):
        return f"F1 {row.f1:.2f}"
    if row.group == "C-count":
        return f"{'ok' if row.correct else 'off by ' + format(row.count_error, '+.0f') if pd.notna(row.count_error) else 'no number'}"
    return "correct" if row.correct else "wrong"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--questions", type=Path, default=Path(f"data/questions/dev_{VERSION}.jsonl"))
    parser.add_argument("--all", action="store_true", help="score every question of the question file")
    args = parser.parse_args()

    questions = [json.loads(line) for line in args.questions.read_text(encoding="utf-8").splitlines()]
    corpus = {q["corpus"] for q in questions}.pop()
    ids = set(json.loads(SPLIT.read_text(encoding="utf-8"))[corpus])
    contracts = {c.doc_id: c for c in cuad.load_contracts() if c.doc_id in ids}

    tables, names = [], []
    for path in args.runs:
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        done = {r["qid"] for r in records}
        qs = questions if args.all else [q for q in questions if q["qid"] in done]
        rows = S.score_run(qs, records, contracts)
        steps = {(r["qid"], r.get("run", 1)): r.get("api_calls", r.get("steps")) for r in records}  # all API calls
        rows["calls"] = [steps.get((q, r)) for q, r in zip(rows.qid, rows.run)]
        name = f"{path.parent.name.removeprefix('agent__')}/{path.stem}"
        names.append(name)
        tables.append(rows)

        print(f"## {name}  ({len(records)} records, {rows.qid.nunique()} questions)\n")
        summary = S.summarize(rows)
        cols = [c for c in ["group", "subtype", "questions", "errors", "correct", "f1", "precision", "recall",
                            "count_abs_error", "hallucination_rate", "abstained", "citation_precision",
                            "citation_recall", "fabricated_citations"] if c in summary]
        print(summary[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        cost = pd.to_numeric(rows.cost_usd, errors="coerce")
        calls = pd.to_numeric(rows.calls, errors="coerce")
        print(f"\ncalls {int(calls.sum())} (p50 {calls.median():.0f}, max {calls.max():.0f} per question); "
              f"cost ${cost.sum():.4f} (p50 ${cost.median():.4f}, max ${cost.max():.4f}); "
              f"errors {int((~rows.status.isin(['ok', 'cannot_attempt'])).sum())}, "
              f"cannot attempt {int((rows.status == 'cannot_attempt').sum())}\n")

    print("## Per question\n")
    qids = sorted(set().union(*(set(t.qid) for t in tables)))
    print("| question | type | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    for qid in qids:
        cells, subtype = [], ""
        for t in tables:
            r = t[t.qid == qid]
            if r.empty:
                cells.append("–")
                continue
            r = r.iloc[0]
            subtype = r.subtype
            if r.status == "cannot_attempt":
                cells.append("cannot attempt")
                continue
            if r.status != "ok":
                cells.append(f"{r.status}: {r.problem}")
                continue
            cites = f"cites {r.correct_citations}/{r.citations}" + (f", {r.fabricated} fabricated" if r.fabricated
                                                                     else "")
            cells.append(f"{headline(r)}, {cites}, {r.calls} calls, ${r.cost_usd:.3f}")
        print(f"| {qid} | {subtype} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
