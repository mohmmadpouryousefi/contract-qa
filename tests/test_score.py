import pandas as pd
import pytest

from contract_qa import score as S
from contract_qa.answers import FinalAnswer
from contract_qa.cuad import Contract, Label

CAP = "In no event shall either party's liability exceed the fees paid in the twelve months before the claim."
LAW = "This Agreement shall be governed by the laws of the State of New York."
FILLER = "The parties agree to cooperate in good faith on all matters. " * 20
EXPIRY = "1 April 2009"  # a whole gold clause shorter than MIN_QUOTE_CHARS
RENEWAL = "This Agreement renews automatically for successive one-year periods."
RENEWAL_SNIPPET = f"Renewal. <omitted> {RENEWAL}"  # "Renewal." is a short fragment, not a whole clause


@pytest.fixture
def contracts(tmp_path):
    def make(doc_id, text, labels):
        path = tmp_path / f"{doc_id}.txt"
        path.write_text(text, encoding="utf-8")
        return Contract(doc_id, path, "AGREEMENT", None, None, None, labels)

    no = Label([], "No")
    return {
        "c1": make("c1", f"1. Term. Ends on {EXPIRY}.\n{FILLER}\n7. Liability.  {CAP}\n\n9. Law. {LAW}\n"
                         f"10. Renewal. Notices go to the addresses above. {RENEWAL}\n",
                   {"Cap On Liability": Label([CAP], "Yes"), "Governing Law": Label([LAW], "New York"),
                    "Expiration Date": Label([EXPIRY], "4/1/2009"),
                    "Renewal Term": Label([RENEWAL_SNIPPET], "successive 1 year")}),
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


def q_value(subtype, kind, category, alternatives, qid="dev-B02"):
    return {"qid": qid, "type": "B", "subtype": f"B-{subtype}", "answer_kind": kind, "categories": [category],
            "gold": {"value": alternatives[0], "alternatives": alternatives}, "doc_id": "c1", "meta": {}}


def test_point2_short_quotes_need_min_length_or_a_whole_clause(contracts):
    """Citing "the" (found inside the right clause) is not a correct citation."""
    q = q_set(["c1"])

    def cite(quote, question=q, answer=None):
        answer = answer or {"kind": "contracts", "doc_ids": ["c1"]}
        return S.score_record(question, rec(answer, [("c1", quote)], qid=question["qid"]), contracts)

    r = cite("the")
    assert r["located"] == 1 and r["correct_citations"] == 0 and r["cite_recall_num"] == 0
    assert cite(CAP[:S.MIN_QUOTE_CHARS - 1])["correct_citations"] == 0
    assert cite(CAP[:S.MIN_QUOTE_CHARS])["correct_citations"] == 1
    # a whole short gold clause counts exactly as it is, but not a piece of it
    qe = q_value("Expiration Date", "date", "Expiration Date", [{"year": 2009, "month": 4, "day": 1}])
    date = {"kind": "date", "value": {"year": 2009, "month": 4, "day": 1}}
    assert cite(EXPIRY, qe, date)["correct_citations"] == 1
    assert cite("April 2009", qe, date)["correct_citations"] == 0
    # a short fragment of an "<omitted>" snippet is not a whole clause
    qr = q_value("Renewal Term", "duration", "Renewal Term", [{"length": 1, "unit": "year", "successive": True}])
    one_year = {"kind": "duration", "value": {"length": 1, "unit": "year", "successive": True}}
    assert cite("Renewal.", qr, one_year)["correct_citations"] == 0
    assert cite(RENEWAL, qr, one_year)["correct_citations"] == 1


def test_point3_combined_questions_need_a_citation_per_category(contracts):
    """'Governed by New York law and caps liability': citing only the law clause is half the evidence."""
    q = {**q_set(["c1", "c2"]), "qid": "dev-C03", "type": "C", "subtype": "C-set",
         "categories": ["Governing Law", "Cap On Liability"]}
    both = {"kind": "contracts", "doc_ids": ["c1", "c2"]}
    r = S.score_record(q, rec(both, [("c1", LAW)], qid="dev-C03"), contracts)
    assert r["correct_citations"] == 1 and (r["cite_recall_num"], r["cite_recall_den"]) == (0, 2)
    # c2 has a governing-law answer but no clause, so only its cap clause can be (and must be) cited
    r = S.score_record(q, rec(both, [("c1", LAW), ("c1", CAP), ("c2", CAP)], qid="dev-C03"), contracts)
    assert r["correct_citations"] == 3 and (r["cite_recall_num"], r["cite_recall_den"]) == (2, 2)
    # citing the cap clause alone in c1 leaves its law clause uncited
    r = S.score_record(q, rec(both, [("c1", CAP), ("c2", CAP)], qid="dev-C03"), contracts)
    assert (r["cite_recall_num"], r["cite_recall_den"]) == (1, 2)


def test_point4_successive_is_required(contracts):
    """Leaving out 'successive' is an invalid answer with a reason, not a silent '1 year' that is marked wrong."""
    q = q_value("Renewal Term", "duration", "Renewal Term", [{"length": 1, "unit": "year", "successive": True}])
    r = S.score_record(q, rec({"kind": "duration", "value": {"length": 1, "unit": "year"}}, qid=q["qid"]),
                       contracts)
    assert r["problem"].startswith("invalid") and r["correct"] == 0.0
    r = S.score_record(q, rec({"kind": "duration", "value": {"length": 12, "unit": "month", "successive": True}},
                              qid=q["qid"]), contracts)
    assert r["problem"] is None and r["correct"] == 1.0
    assert "successive" in FinalAnswer.model_json_schema()["$defs"]["Duration"]["required"]


def test_point5_counts_report_how_far_off(contracts):
    qc = {"qid": "dev-C10", "type": "C", "subtype": "C-count", "answer_kind": "count",
          "categories": ["Cap On Liability"], "gold": {"value": 2}, "doc_id": None, "meta": {"members": ["c1", "c2"]}}
    r = S.score_record(qc, rec({"kind": "count", "value": 3}, qid="dev-C10"), contracts)
    assert r["correct"] == 0.0
    assert (r["count_error"], r["count_abs_error"], r["count_rel_error"]) == (1.0, 1.0, 0.5)
    r = S.score_record(qc, rec({"kind": "not_found"}, qid="dev-C10"), contracts)  # a count of 0
    assert (r["count_answered"], r["count_error"], r["count_rel_error"]) == (1.0, -2.0, 1.0)
    r = S.score_record(qc, rec({"kind": "yes_no", "value": True}, qid="dev-C10"), contracts)  # no number
    assert r["count_answered"] == 0.0 and pd.isna(r["count_abs_error"])
    records = [rec({"kind": "count", "value": v}, qid="dev-C10", run=i) for i, v in enumerate((2, 3, 6), 1)]
    row = S.summarize(S.score_run([qc], records, contracts)).iloc[0]
    assert row["correct"] == pytest.approx(1 / 3)
    assert row["count_abs_error"] == pytest.approx(5 / 3) and row["count_rel_error"] == pytest.approx(5 / 6)
    assert row["count_error"] == pytest.approx(5 / 3) and row["count_answered"] == 1.0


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
