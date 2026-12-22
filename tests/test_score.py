import pandas as pd
import pytest

from contract_qa import score as S
from contract_qa.cuad import Contract, Label

CAP = "In no event shall either party's liability exceed the fees paid in the twelve months before the claim."
LAW = "This Agreement shall be governed by the laws of the State of New York."
FILLER = "The parties agree to cooperate in good faith on all matters. " * 20


@pytest.fixture
def contracts(tmp_path):
    def make(doc_id, text, labels):
        path = tmp_path / f"{doc_id}.txt"
        path.write_text(text, encoding="utf-8")
        return Contract(doc_id, path, "AGREEMENT", None, None, None, labels)

    no = Label([], "No")
    return {
        "c1": make("c1", f"1. Term.\n{FILLER}\n7. Liability.  {CAP}\n\n9. Law. {LAW}\n",
                   {"Cap On Liability": Label([CAP], "Yes"), "Governing Law": Label([LAW], "New York")}),
        "c2": make("c2", f"{FILLER}\n{CAP}\n", {"Cap On Liability": Label([CAP], "Yes"),
                                                  "Governing Law": Label([], None)}),
        "c3": make("c3", FILLER, {"Cap On Liability": no, "Governing Law": Label([], None)}),
    }


def q_set(members, ignore=()):
    return {"qid": "dev-A01", "type": "A", "subtype": "A", "answer_kind": "contracts",
            "categories": ["Cap On Liability"], "gold": {"doc_ids": members, "ignore": list(ignore)},
            "doc_id": None, "meta": {}}


def q_law():
    return {"qid": "dev-B01", "type": "B", "subtype": "B-Governing Law", "answer_kind": "governing_law",
            "categories": ["Governing Law"], "gold": {"value": "New York", "alternatives": ["New York"]},
            "doc_id": "c1", "meta": {}}


def q_d():
    return {"qid": "dev-D01", "type": "D", "subtype": "D-Governing Law", "answer_kind": "governing_law",
            "categories": ["Governing Law"], "gold": {"not_found": True}, "doc_id": "c3", "meta": {}}


def rec(answer, citations=(), qid="dev-A01", run=1, status="ok"):
    return {"qid": qid, "run": run, "status": status,
            "final": {"answer": answer, "citations": [{"doc_id": d, "quote": t} for d, t in citations]}}


def test_set_scoring_and_citations(contracts):
    r = S.score_record(q_set(["c1", "c2"]), rec({"kind": "contracts", "doc_ids": ["c1", "c3"]},
                                                [("c1", CAP), ("c3", "cooperate in good faith")]), contracts)
    assert (r["precision"], r["recall"], r["exact"]) == (0.5, 0.5, 0.0)
    assert r["citations"] == 2 and r["correct_citations"] == 1 and r["fabricated"] == 0
    assert (r["cite_recall_num"], r["cite_recall_den"]) == (1, 1)


def test_ignored_contracts_are_neither_right_nor_wrong(contracts):
    r = S.score_record(q_set(["c1", "c2"], ignore=["c3"]),
                       rec({"kind": "contracts", "doc_ids": ["c1", "c2", "c3"]}, [("c3", "cooperate")]), contracts)
    assert r["exact"] == 1.0 and r["f1"] == 1.0 and r["citations"] == 0


def test_not_found_is_an_empty_set(contracts):
    r = S.score_record(q_set(["c1"]), rec({"kind": "not_found"}), contracts)
    assert r["f1"] == 0.0 and r["abstained"] == 1.0


def test_quote_matching_tolerates_format_only(contracts):
    q = q_set(["c1"])
    messy = CAP.upper().replace("'", "’").replace(" ", "\n  ")
    r = S.score_record(q, rec({"kind": "contracts", "doc_ids": ["c1"]}, [("c1", messy)]), contracts)
    assert r["correct_citations"] == 1
    near = CAP.replace("twelve", "twelv")  # OCR-style noise: located by fuzzy match
    r = S.score_record(q, rec({"kind": "contracts", "doc_ids": ["c1"]}, [("c1", near)]), contracts)
    assert r["located"] == 1 and r["correct_citations"] == 1
    r = S.score_record(q, rec({"kind": "contracts", "doc_ids": ["c1"]},
                              [("c1", "The licensee shall pay royalties quarterly to the licensor.")]), contracts)
    assert r["fabricated"] == 1 and r["correct_citations"] == 0
    r = S.score_record(q, rec({"kind": "contracts", "doc_ids": ["c1"]}, [("nope", CAP)]), contracts)
    assert r["fabricated"] == 1


def test_citing_a_whole_section_is_not_correct(contracts):
    # overlaps the gold clause, but most characters are outside it
    quote = FILLER.strip() + " 7. Liability. " + CAP
    r = S.score_record(q_set(["c1"]), rec({"kind": "contracts", "doc_ids": ["c1"]}, [("c1", quote)]), contracts)
    assert r["located"] == 1 and r["correct_citations"] == 0
    part = CAP[:40]  # a piece of the clause is fine
    r = S.score_record(q_set(["c1"]), rec({"kind": "contracts", "doc_ids": ["c1"]}, [("c1", part)]), contracts)
    assert r["correct_citations"] == 1


def test_value_question(contracts):
    q = q_law()
    r = S.score_record(q, rec({"kind": "governing_law", "value": "the State of New York, U.S.A."},
                              [("c1", LAW)], qid=q["qid"]), contracts)
    assert r["correct"] == 1.0 and r["correct_citations"] == 1 and r["cite_recall_den"] == 1
    r = S.score_record(q, rec({"kind": "governing_law", "value": "Delaware"}, qid=q["qid"]), contracts)
    assert r["correct"] == 0.0
    r = S.score_record(q, rec({"kind": "count", "value": 3}, qid=q["qid"]), contracts)
    assert r["correct"] == 0.0  # wrong kind


def test_d_question(contracts):
    q = q_d()
    r = S.score_record(q, rec({"kind": "not_found"}, qid=q["qid"]), contracts)
    assert r["correct"] == 1.0 and r["hallucinated"] == 0.0
    r = S.score_record(q, rec({"kind": "governing_law", "value": "New York"}, [("c3", "cooperate")],
                              qid=q["qid"]), contracts)
    assert r["correct"] == 0.0 and r["hallucinated"] == 1.0 and r["false_citations"] == 1


def test_yes_no_and_count(contracts):
    q = {"qid": "q", "type": "B", "subtype": "B-yes_no", "answer_kind": "yes_no", "categories": ["Cap On Liability"],
         "gold": {"value": False}, "doc_id": "c3", "meta": {}}
    assert S.score_record(q, rec({"kind": "not_found"}, qid="q"), contracts)["correct"] == 1.0
    assert S.score_record(q, rec({"kind": "yes_no", "value": True}, qid="q"), contracts)["correct"] == 0.0
    qc = {"qid": "c", "type": "C", "subtype": "C-count", "answer_kind": "count", "categories": ["Cap On Liability"],
          "gold": {"value": 2}, "doc_id": None, "meta": {"members": ["c1", "c2"]}}
    r = S.score_record(qc, rec({"kind": "count", "value": 2}, [("c2", CAP)], qid="c"), contracts)
    assert r["correct"] == 1.0 and r["correct_citations"] == 1


def test_errors_invalid_and_cannot_attempt(contracts):
    q = q_set(["c1"])
    assert S.score_record(q, {"qid": "dev-A01", "status": "error", "final": None}, contracts)["f1"] == 0.0
    bad = S.score_record(q, rec({"kind": "contracts"}), contracts)  # doc_ids missing: invalid final answer
    assert bad["problem"].startswith("invalid") and bad["f1"] == 0.0
    skip = S.score_record(q, {"qid": "dev-A01", "status": "cannot_attempt", "final": None}, contracts)
    assert "correct" not in skip
    rows = S.score_run([q], [{"qid": "dev-A01", "run": 1, "status": "cannot_attempt", "final": None}], contracts)
    table = S.summarize(rows)  # reported as "can't attempt", not dropped and not scored 0
    assert table.to_dict("records")[0] == {"group": "A", "subtype": "A", "questions": 1, "attempted_runs": 0,
                                           "cannot_attempt_runs": 1}


def test_doc_ids_match_on_format_only(contracts):
    q = q_set(["c1", "c2"])
    r = S.score_record(q, rec({"kind": "contracts", "doc_ids": ["C1", " c-2 "]}, [("C 1", CAP)]), contracts)
    assert r["exact"] == 1.0 and r["correct_citations"] == 1 and r["fabricated"] == 0


def test_summary_is_per_group(contracts):
    records = [rec({"kind": "contracts", "doc_ids": ["c1"]}, [("c1", CAP)]),
               rec({"kind": "governing_law", "value": "New York"}, [("c1", LAW)], qid="dev-B01")]
    table = S.summarize(S.score_run([q_set(["c1", "c2"]), q_law()], records, contracts))
    assert list(table.group) == ["A", "B-value"]
    assert table.set_index("group").loc["A", "f1"] == pytest.approx(2 / 3)


def test_stability_is_pairwise_with_scorer_matching():
    q = q_law()
    from contract_qa.answers import FinalAnswer
    a = FinalAnswer.model_validate({"answer": {"kind": "governing_law", "value": "New York"}}).answer
    b = FinalAnswer.model_validate({"answer": {"kind": "governing_law", "value": "State of New York, USA"}}).answer
    c = FinalAnswer.model_validate({"answer": {"kind": "not_found"}}).answer
    assert S.stable(q, [a, b]) and not S.stable(q, [a, b, c])
    qs = q_set(["c1"], ignore=["c3"])
    x = FinalAnswer.model_validate({"answer": {"kind": "contracts", "doc_ids": ["c1", "c3"]}}).answer
    y = FinalAnswer.model_validate({"answer": {"kind": "contracts", "doc_ids": ["c1"]}}).answer
    assert S.same_answer(qs, x, y)
    yn = {"answer_kind": "yes_no", "gold": {}}
    no = FinalAnswer.model_validate({"answer": {"kind": "yes_no", "value": False}}).answer
    assert S.same_answer(yn, no, c)
    d1 = FinalAnswer.model_validate({"answer": {"kind": "duration", "value": {"length": 1, "unit": "year",
                                                                               "successive": True}}}).answer
    d2 = FinalAnswer.model_validate({"answer": {"kind": "duration", "value": {"length": 12, "unit": "month",
                                                                               "successive": True}}}).answer
    assert S.same_answer({"answer_kind": "duration", "gold": {}}, d1, d2)


def test_paired_bootstrap():
    a = pd.Series({"q1": 1.0, "q2": 0.0, "q3": 1.0, "q4": 1.0})
    b = pd.Series({"q1": 1.0, "q2": 1.0, "q3": 1.0, "q4": float("nan")})  # q4 not attempted by b
    out = S.paired_bootstrap([a, b], n=500)
    assert out["questions"] == 3
    assert out["versions"][0][0] == pytest.approx(2 / 3) and out["versions"][1][0] == 1.0
    diff, lo, hi = out["diffs"][(0, 1)]
    assert diff == pytest.approx(1 / 3) and lo <= diff <= hi
