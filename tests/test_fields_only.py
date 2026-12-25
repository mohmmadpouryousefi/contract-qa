"""The fields-only baseline, over a few hand-made rows (no database, no API calls)."""

import pytest

from contract_qa import fields_only
from contract_qa.answers import FinalAnswer

FIELDS = {  # (doc_id, field) -> (value, quote, places)
    ("a", "governing_law"): ("New York", "New York law governs.", ["new york"]),
    ("b", "governing_law"): ("Delaware", "Delaware law governs.", ["delaware"]),
    ("c", "governing_law"): (None, None, None),
    ("a", "termination_for_convenience"): (True, "Either party may terminate on 30 days' notice.", None),
    ("b", "termination_for_convenience"): (True, "The buyer may terminate at any time.", None),
    ("c", "termination_for_convenience"): (False, "Only for breach.", None),
    ("a", "expiration_date"): ("perpetual", "It continues until terminated.", None),
    ("b", "expiration_date"): ({"year": 2020, "month": 12, "day": 31}, "It ends on December 31, 2020.", None),
}


class Rows(list):
    def fetchall(self):
        return list(self)

    def fetchone(self):
        return self[0] if self else None


class Conn:
    """Answers the module's three queries from FIELDS."""

    def execute(self, sql, params=()):
        if sql == fields_only.ONE:
            row = FIELDS.get(tuple(params))
            return Rows([row[:2]] if row else [])
        if sql == fields_only.TERMINATION:
            return Rows([(d, v[1]) for (d, f), v in FIELDS.items() if f == "termination_for_convenience" and v[0]])
        assert sql == fields_only.LAW
        return Rows([(d, v[1]) for (d, f), v in FIELDS.items() if f == "governing_law" and params[0] in (v[2] or [])])


def q(kind, categories, doc_id=None, **meta):
    return {"qid": "dev-X01", "answer_kind": kind, "categories": categories, "doc_id": doc_id, "meta": meta}


TFC, LAW, EXPIRY = "Termination For Convenience", "Governing Law", "Expiration Date"


@pytest.mark.parametrize(("question", "answer", "n_citations"), [
    (q("governing_law", [LAW], "a"), {"kind": "governing_law", "value": "New York"}, 1),
    (q("governing_law", [LAW], "c"), {"kind": "not_found"}, 0),
    (q("date", [EXPIRY], "a"), {"kind": "date", "value": "perpetual"}, 1),
    (q("date", [EXPIRY], "b"), {"kind": "date", "value": {"year": 2020, "month": 12, "day": 31}}, 1),
    (q("yes_no", [TFC], "a"), {"kind": "yes_no", "value": True}, 1),
    (q("yes_no", [TFC], "c"), {"kind": "yes_no", "value": False}, 0),  # a "no" cites nothing
    (q("contracts", [TFC]), {"kind": "contracts", "doc_ids": ["a", "b"]}, 2),
    (q("count", [TFC]), {"kind": "count", "value": 2}, 2),
    (q("contracts", [LAW, TFC], place="new york"), {"kind": "contracts", "doc_ids": ["a"]}, 2),  # one per condition
])
def test_answers_come_from_the_fields(question, answer, n_citations):
    r = fields_only.record(Conn(), question, run=1)
    assert r["status"] == "ok" and r["final"]["answer"] == answer and len(r["final"]["citations"]) == n_citations
    FinalAnswer.model_validate(r["final"])
    assert r["usage"]["cost_usd"] == 0 and r["steps"] == 0


@pytest.mark.parametrize("question", [
    q("contracts", ["Exclusivity"]), q("yes_no", ["Insurance"], "a"), q("duration", ["Renewal Term"], "a"),
    q("contracts", [LAW, "Non-Compete"], place="new york"), q("contracts", ["Renewal Term"]),
])
def test_a_question_without_a_field_is_cannot_attempt_not_wrong(question):
    r = fields_only.record(Conn(), question, run=1)
    assert r["status"] == "cannot_attempt" and r["final"] is None


def test_a_contract_missing_from_the_database_is_an_error_not_an_answer():
    with pytest.raises(LookupError):
        fields_only.record(Conn(), q("governing_law", [LAW], "zzz"), run=1)
