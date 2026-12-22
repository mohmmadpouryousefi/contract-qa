"""Checks against the downloaded data; skipped on a clean checkout (run scripts/download_data.py first).

The numbers are the plan's step-1 findings (notes/plan.md), or the corrections recorded in notes/gold.md.
"""

import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from contract_qa import cuad
from contract_qa import score as S
from contract_qa.gold import VALUE_GOLD, facts_for
from contract_qa.names import clean_parties
from contract_qa.questions import (
    CATEGORY_PAIRS,
    MAX_SAME_VALUE,
    MIN_A_YES,
    MIN_SET_SIZE,
    N_B_PER_GROUP,
    N_C_COUNT,
    N_C_LAW,
    N_D_PER_FIELD,
    VERSION,
    generate,
    value_key,
)
from contract_qa.split import make_split

pytestmark = pytest.mark.skipif(not (cuad.RAW_DIR / "master_clauses.csv").exists()
                                or not cuad.EXTRACTOR_GOLD.exists(), reason="data not downloaded")

SPLIT = Path("data/processed/split.json")
PLAN_YES = {"Anti-Assignment": 147, "Cap On Liability": 106, "License Grant": 101, "Audit Rights": 87,
            "Termination For Convenience": 79, "Post-Termination Services": 75, "Insurance": 69, "Exclusivity": 68,
            "Minimum Commitment": 59, "Revenue/Profit Sharing": 55, "Non-Transferable License": 53,
            "Ip Ownership Assignment": 50, "Change Of Control": 49, "Non-Compete": 46, "Uncapped Liability": 45}


@pytest.fixture(scope="module")
def contracts():
    return cuad.load_contracts()


@pytest.fixture(scope="module")
def facts(contracts):
    return {c.doc_id: facts_for(c) for c in contracts}


def test_same_200_as_the_extractor(contracts):
    assert len(contracts) == 200
    assert {c.doc_id for c in contracts} == set(cuad.load_extractor_split())
    assert len({cuad.key(c.doc_id) for c in contracts}) == 200  # the scorer matches IDs on key()


def test_every_clause_part_is_located(contracts):
    """Plan step 1: 5,170 snippets over all categories, 5,431 parts after splitting on <omitted>, all found."""
    df = pd.read_csv(cuad.RAW_DIR / "master_clauses.csv")
    by_id = {c.doc_id: c for c in contracts}
    clause_cols = [c for c in df.columns if not c.rstrip().endswith("Answer") and c != "Filename"]
    snippets = parts = found = 0
    for _, row in df.iterrows():
        c = by_id.get(Path(row["Filename"]).stem)
        if c is None:
            continue
        text = cuad.normalized_text(c.txt_path)
        for col in clause_cols:
            s = cuad.parse_snippets(row[col])
            snippets += len(s)
            for part in cuad.snippet_parts(s):
                parts += 1
                found += cuad.normalize(part) in text
    assert (snippets, parts, found) == (5170, 5431, 5431)


def test_yes_counts_match_the_plan(facts):
    assert {cat: sum(f.yes[cat] for f in facts.values()) for cat in PLAN_YES} == PLAN_YES


def test_value_label_states(facts):
    """Clause and answer presence per value category (notes/gold.md explains the clause-only cases)."""
    def states(cat):
        return Counter(("clause" if f.has_clause[cat] else "-") + "/" + ("answer" if f.has_answer[cat] else "-")
                       for f in facts.values())
    assert states("Governing Law") == {"clause/answer": 169, "-/-": 26, "clause/-": 4, "-/answer": 1}
    assert states("Renewal Term") == {"clause/answer": 65, "-/-": 128, "clause/-": 5, "-/answer": 2}
    assert states("Notice Period To Terminate Renewal") == {"clause/answer": 44, "-/-": 151, "clause/-": 5}
    assert states("Expiration Date") == {"clause/answer": 128, "-/-": 36, "clause/-": 36}
    skips = Counter((cat, f.value[cat].skip) for f in facts.values() for cat in VALUE_GOLD
                    if f.value[cat].skip not in (None, "no answer"))
    assert skips == {("Renewal Term", "renewal count"): 3, ("Renewal Term", "several values"): 1,
                     ("Notice Period To Terminate Renewal", "several values"): 1,
                     ("Expiration Date", "unparsed"): 4, ("Expiration Date", "suspect century"): 2,
                     ("Governing Law", "several places"): 7, ("Governing Law", "redacted or empty"): 1,
                     ("Governing Law", "not a place"): 1}


def test_gold_spans_exist_for_every_clause(contracts):
    for c in contracts:
        for cat, label in c.labels.items():
            assert bool(cuad.gold_spans(c, [cat])) == bool(label.snippets)


def test_party_names(contracts, facts):
    counts = Counter(len(clean_parties(c.parties_raw)) for c in contracts)
    assert counts == {2: 189, 1: 10, 0: 1}
    refs = [f.ref.lower() for f in facts.values() if f.ref]
    assert len(refs) == len(set(refs)) == 199
    extractor_dev = [d for d, s in cuad.load_extractor_split().items() if s == "dev"]
    assert all(facts[d].ref for d in extractor_dev)


def test_split_file_is_reproducible(contracts, facts):
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    extractor = cuad.load_extractor_split()
    forced = {d for d, s in extractor.items() if s == "dev"}
    n_tokens = {c.doc_id: round(len(cuad.read_text(c.txt_path)) / 4) for c in contracts}
    assert make_split(list(facts.values()), n_tokens, forced) == split
    dev, test = set(split["dev"]), set(split["test"])
    assert len(dev) == len(test) == 100 and not dev & test and dev | test == set(facts)
    assert forced <= dev


def test_test_corpus_supports_every_template(facts):
    """Checked on labels only; test questions are generated at protocol step 4."""
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    for corpus in ("dev", "test"):
        fs = [facts[d] for d in split[corpus]]
        assert all(sum(f.yes[cat] for f in fs) >= MIN_A_YES for cat in PLAN_YES)
        for cat in VALUE_GOLD:
            assert sum(1 for f in fs if f.ref and f.value_ok(cat)) >= N_B_PER_GROUP
            assert sum(1 for f in fs if f.ref and f.value_absent(cat)) >= N_D_PER_FIELD
            values = Counter(value_key(f.value[cat].value) for f in fs if f.ref and f.value_ok(cat))
            assert sum(min(n, MAX_SAME_VALUE) for n in values.values()) >= N_B_PER_GROUP
        for a, b in CATEGORY_PAIRS:
            assert sum(f.yes[a] and f.yes[b] for f in fs) >= MIN_SET_SIZE
        places = Counter(p for f in fs if f.law_places for p in f.law_places)
        top = sorted(places, key=lambda p: (-places[p], p))[:N_C_LAW]
        for place in top:  # enough categories for distinct picks, whatever the earlier picks were
            ok = [cat for cat in PLAN_YES
                  if sum(bool(f.law_places and place in f.law_places and f.yes[cat]) for f in fs) >= MIN_SET_SIZE]
            assert len(ok) >= N_C_LAW
        assert len(PLAN_YES) - N_C_LAW >= N_C_COUNT


def dev_questions():
    path = Path(f"data/questions/dev_{VERSION}.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_dev_questions_are_reproducible(facts):
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    regenerated = [q.to_json() for q in generate("dev", [facts[d] for d in split["dev"]])]
    assert regenerated == dev_questions()
    assert Counter(q["type"] for q in regenerated) == {"A": 15, "B": 40, "C": 10, "D": 8}


def oracle_citation(c: cuad.Contract, categories: list[str]) -> list[dict]:
    """Per category with a clause: its shortest gold part that the scorer accepts as a citation on its own (at
    most MAX_CITATION_CHARS, and at least MIN_QUOTE_CHARS unless it is a whole clause)."""
    out = []
    for cat in categories:
        ok = []
        for snippet in c.labels[cat].snippets:
            parts = cuad.snippet_parts([snippet])
            ok += [p for p in parts if len(cuad.normalize(p)) <= S.MAX_CITATION_CHARS
                   and (len(parts) == 1 or len(cuad.normalize(p)) >= S.MIN_QUOTE_CHARS)]
        if ok:
            out.append({"doc_id": c.doc_id, "quote": min(ok, key=len)})
    return out


def oracle(q: dict, by_id: dict) -> dict:
    """The gold answer, citing in each contract the shortest acceptable gold part of every category."""
    g, kind = q["gold"], q["answer_kind"]
    if q["type"] == "D":
        return {"answer": {"kind": "not_found"}, "citations": []}
    if kind == "contracts":
        cites = [x for d in g["doc_ids"] for x in oracle_citation(by_id[d], q["categories"])]
        return {"answer": {"kind": "contracts", "doc_ids": g["doc_ids"]}, "citations": cites}
    if kind == "count":
        cites = [x for d in q["meta"]["members"] for x in oracle_citation(by_id[d], q["categories"])]
        return {"answer": {"kind": "count", "value": g["value"]}, "citations": cites}
    cites = oracle_citation(by_id[q["doc_id"]], q["categories"]) if g.get("value") is not False else []
    return {"answer": {"kind": kind, "value": g["value"]}, "citations": cites}


def test_gold_oracle_scores_perfectly(contracts):
    """End to end: answering every dev question with its own gold scores 1.0 everywhere."""
    by_id = {c.doc_id: c for c in contracts}
    questions = dev_questions()
    records = [{"qid": q["qid"], "run": run, "status": "ok", "final": oracle(q, by_id)}
               for q in questions for run in (1, 2, 3)]
    rows = S.score_run(questions, records, by_id)
    assert rows.correct.eq(1.0).all(), rows[rows.correct < 1][["qid", "problem", "final"]]
    assert rows.fabricated.sum() == 0
    table = S.summarize(rows)
    assert table.citation_precision.dropna().eq(1.0).all()
    assert table.citation_recall.dropna().eq(1.0).all()
    assert S.stability(questions, records).stable.all()
