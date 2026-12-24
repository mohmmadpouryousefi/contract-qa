"""The per-contract baseline without API calls: schema, one call, quote checks, combining verdicts into answers."""

import json
from types import SimpleNamespace

from contract_qa import baseline
from contract_qa.answers import FinalAnswer
from contract_qa.cuad import YES_NO_CATEGORIES

TEXT = ("1. ASSIGNMENT. Neither party may assign this Agreement without the prior written consent of the other party. "
        "2. LAW. This Agreement shall be governed by the laws of the State of New York. "
        "3. CONTROL. A change of control of either party shall be deemed an assignment requiring consent.")


def verdicts(law=None, law_quote=None, **present):
    """Verdicts with the given items present (field name -> quote); everything else absent."""
    v = {name: {"present": False, "quote": None} for name, _ in baseline.ITEMS.values()}
    for name, quote in present.items():
        v[name] = {"present": True, "quote": quote}
    v[baseline.LAW_FIELD] = {"value": law, "quote": law_quote}
    return v


class FakeClient:
    model = "gemini-3.5-flash-lite"

    def __init__(self, text):
        self.text, self.calls = text, []

    def generate(self, contents, config):
        self.calls.append((contents, config))
        usage = SimpleNamespace(prompt_token_count=1000, candidates_token_count=200, thoughts_token_count=None)
        return SimpleNamespace(text=self.text, usage_metadata=usage)


def test_schema_has_every_item_with_its_question():
    schema = baseline.response_schema()
    assert "$ref" not in json.dumps(schema) and "$defs" not in schema
    props = schema["properties"]
    assert len(props) == len(YES_NO_CATEGORIES) + 3
    for name, question in baseline.ITEMS.values():
        assert props[name]["description"] == question
        assert set(props[name]["required"]) == {"present", "quote"}
    assert props[baseline.LAW_FIELD]["description"] == baseline.LAW_QUESTION
    assert set(schema["required"]) == set(props)
    assert all(q in baseline.SYSTEM_PROMPTS[baseline.VERSION] for _, q in baseline.ITEMS.values())


def test_read_contract_parses_and_prices():
    v = verdicts(anti_assignment="Neither party may assign this Agreement")
    client = FakeClient(json.dumps(v))
    r = baseline.read_contract(client, TEXT)
    assert r["status"] == "ok" and r["verdicts"] == v and r["problem"] is None
    assert client.calls[0][0] == [TEXT]
    assert client.calls[0][1].response_json_schema == baseline.response_schema()
    assert r["usage"]["cost_usd"] == (1000 * 0.30 + 200 * 2.50) / 1e6


def test_read_contract_invalid_response_is_an_error_not_a_crash():
    for text in ("", "not json", json.dumps({"anti_assignment": {"present": True}})):
        r = baseline.read_contract(FakeClient(text), TEXT)
        assert r["status"] == "error" and r["verdicts"] is None and r["problem"].startswith("invalid response")
        assert r["usage"]["input_tokens"] == 1000


def test_check_quotes_marks_claimed_items_only():
    v = verdicts(anti_assignment="Neither party may assign this Agreement without the prior written consent",
                 insurance="The Supplier shall maintain insurance of five million dollars.",
                 law="New York", law_quote="governed by the laws of the State of New York")
    v["audit_rights"] = {"present": False, "quote": "made up but not claimed"}
    checks = baseline.check_quotes(v, TEXT)
    assert checks == {"anti_assignment": "verified", "insurance": "not_found", baseline.LAW_FIELD: "verified"}


def q(qid, qtype, categories, kind="contracts", **meta):
    return {"qid": qid, "type": qtype, "categories": categories, "answer_kind": kind, "meta": meta}


PER_CONTRACT = {
    "a": verdicts(law="the State of New York, U.S.A.", law_quote="LAW Q a",
                  change_of_control="COC Q a", anti_assignment="ASSIGN Q a"),
    "b": verdicts(law="Delaware", law_quote="LAW Q b", change_of_control="COC Q b"),
    "c": verdicts(law="New York", law_quote="LAW Q c", anti_assignment="ASSIGN Q c"),
    "d": None,  # the call failed
}


def test_answer_single_category():
    final = baseline.answer(q("A13", "A", ["Change Of Control"]), PER_CONTRACT)
    FinalAnswer.model_validate(final)
    assert final["answer"] == {"kind": "contracts", "doc_ids": ["a", "b"]}
    assert final["citations"] == [{"doc_id": "a", "quote": "COC Q a"}, {"doc_id": "b", "quote": "COC Q b"}]


def test_answer_law_and_category_uses_law_places_and_cites_both():
    question = q("C03", "C", ["Governing Law", "Change Of Control"], place="new york", category="Change Of Control")
    final = baseline.answer(question, PER_CONTRACT)
    assert final["answer"]["doc_ids"] == ["a"]  # b is Delaware, c has no change of control
    assert final["citations"] == [{"doc_id": "a", "quote": "LAW Q a"}, {"doc_id": "a", "quote": "COC Q a"}]


def test_answer_pair_needs_both_and_count_counts():
    pair = q("C07", "C", ["Anti-Assignment", "Change Of Control"])
    assert baseline.answer(pair, PER_CONTRACT)["answer"]["doc_ids"] == ["a"]
    count = baseline.answer(q("C08", "C", ["Anti-Assignment"], kind="count", members=["gold", "unused"]),
                            PER_CONTRACT)
    FinalAnswer.model_validate(count)
    assert count["answer"] == {"kind": "count", "value": 2}
    assert len(count["citations"]) == 2


def test_answer_renewal_and_notice_items():
    v = {"x": verdicts(renewal_term="R Q", notice_period_to_terminate_renewal="N Q"), "y": verdicts(renewal_term="R")}
    assert baseline.answer(q("C01", "C", ["Renewal Term"]), v)["answer"]["doc_ids"] == ["x", "y"]
    notice = q("C02", "C", ["Notice Period To Terminate Renewal"])
    assert baseline.answer(notice, v)["answer"]["doc_ids"] == ["x"]


def test_question_records_cannot_attempt_b_d_and_share_the_cost():
    questions = [q("A13", "A", ["Change Of Control"]), q("C07", "C", ["Anti-Assignment", "Change Of Control"]),
                 q("B04", "B", ["Insurance"], kind="yes_no"), q("D03", "D", ["Governing Law"], kind="governing_law")]
    cache = [{"doc_id": d, "verdicts": v,
              "usage": {"input_tokens": 1000, "output_tokens": 100, "thinking_tokens": 0, "cost_usd": 0.01,
                        "wall_s": 2.0}} for d, v in PER_CONTRACT.items()]
    cache[-1]["usage"]["cost_usd"] = None  # a failed call may have no price
    records = baseline.question_records(questions, cache, run=1, model="m")
    assert [r["status"] for r in records] == ["ok", "ok", "cannot_attempt", "cannot_attempt"]
    ok = records[:2]
    assert all(r["pass_usage"]["cost_usd"] == 0.03 and r["usage"]["cost_usd"] == 0.015 for r in ok)
    assert sum(r["usage"]["input_tokens"] for r in ok) == 4000
    assert ok[0]["contracts_failed"] == 1 and all(r["steps"] == 2 for r in ok)  # 4 calls over 2 questions
    assert records[2]["final"] is None and "usage" not in records[2]
