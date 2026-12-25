"""The agent loop with a scripted model: no API calls, no database."""

import json

import pytest

from contract_qa import agent
from contract_qa import score as S
from contract_qa.agent import ToolCall, Turn
from contract_qa.answers import FinalAnswer
from contract_qa.cuad import Contract, Label
from contract_qa.gemini import gemini_schema
from contract_qa.tools import cap

LAW = "This Agreement shall be governed by the laws of the State of New York."
USAGE = {"input_tokens": 1000, "output_tokens": 100, "thinking_tokens": 50}


class ScriptedClient:
    """Plays back a list of turns; records what the loop sent."""
    model = "gemini-3.5-flash-lite"

    def __init__(self, turns):
        self.turns, self.sent, self.started = list(turns), [], None

    def start(self, system, question, tools):
        self.started = {"system": system, "question": question, "tools": [t["name"] for t in tools]}
        return self, self.turns.pop(0)

    def send(self, results, note=None):
        self.sent.append({"results": results, "note": note})
        if not self.turns:
            raise RuntimeError("script exhausted")
        return self.turns.pop(0)


class StubTools:
    def __init__(self, quote_problems=()):
        self.calls, self.quote_problems = [], list(quote_problems)  # one list of problems per final answer checked

    def verify_quotes(self, citations):
        return self.quote_problems.pop(0) if self.quote_problems else []

    def begin(self, qid, settings=None):
        self.qid, self.settings = qid, settings

    def end(self):
        zero = {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cost_usd": 0.0, "wall_s": 0.0}
        return {"checks": {}, "usage": zero, "calls": 0.0, "cached_calls": 0.0}

    def call(self, name, args):
        self.calls.append((name, args))
        return {"results": [{"chunk_id": 7, "doc_id": "c1", "text": LAW}]}


def turn(*calls):
    return Turn([ToolCall(name, args, id=str(i)) for i, (name, args) in enumerate(calls)], usage=USAGE)


FINAL = {"answer": {"kind": "governing_law", "value": "New York"}, "citations": [{"doc_id": "c1", "quote": LAW}]}


def test_tools_then_final_answer_makes_a_scorable_record(tmp_path):
    client = ScriptedClient([turn(("search_clauses", {"query": "governing law"})), turn(("final_answer", FINAL))])
    tools = StubTools()
    record = agent.answer("Which law governs the agreement between A and B?", client, tools)
    assert record["status"] == "ok" and record["final"] == FinalAnswer.model_validate(FINAL).model_dump(mode="json")
    assert record["agent_version"] == agent.AGENT_VERSION
    assert tools.calls == [("search_clauses", {"query": "governing law"})]
    assert client.started["question"] == "Which law governs the agreement between A and B?"
    assert client.started["tools"] == [t["name"] for t in agent.tool_specs(agent.AGENT_VERSION)]
    assert record["steps"] == 2 and record["usage"]["input_tokens"] == 2000 and record["usage"]["cost_usd"] > 0
    assert [t["tool"] for t in record["trace"]] == ["search_clauses", "final_answer"]
    json.dumps(record)  # the record is written as one JSON line

    path = tmp_path / "c1.txt"
    path.write_text(f"Preamble.\n\n9. Law. {LAW}\n", encoding="utf-8")
    contracts = {"c1": Contract("c1", path, "AGREEMENT", None, None, None,
                                {"Governing Law": Label([LAW], "New York")})}
    q = {"qid": "dev-B01", "type": "B", "subtype": "B-Governing Law", "answer_kind": "governing_law",
         "categories": ["Governing Law"], "gold": {"value": "New York", "alternatives": ["New York"]},
         "doc_id": "c1", "meta": {}}
    row = S.score_record(q, {"qid": "dev-B01", "run": 1, **record}, contracts)
    assert row["correct"] == 1.0 and row["correct_citations"] == 1 and row["cost_usd"] == record["usage"]["cost_usd"]


def test_invalid_final_answer_is_sent_back_then_fixed():
    bad = {"answer": {"kind": "duration", "value": {"length": 1, "unit": "year"}}}  # successive missing
    good = {"answer": {"kind": "duration", "value": {"length": 1, "unit": "year", "successive": True}}}
    client = ScriptedClient([turn(("final_answer", bad)), turn(("final_answer", good))])
    record = agent.answer("q", client, StubTools())
    assert record["status"] == "ok" and record["final"]["answer"]["value"]["successive"] is True
    assert "invalid final answer" in client.sent[0]["results"][0][1]["error"]


def test_too_many_invalid_answers_is_an_error():
    bad = {"answer": {"kind": "count", "value": -1}}
    client = ScriptedClient([turn(("final_answer", bad))] * (agent.MAX_INVALID_FINALS + 1))
    record = agent.answer("q", client, StubTools())
    assert record["status"] == "error" and record["problem"] == "invalid final answer" and record["final"] is None


def test_turn_limit_and_last_turn_warning():
    client = ScriptedClient([turn(("search_clauses", {"query": "x"}))] * 3)
    record = agent.answer("q", client, StubTools(), max_steps=3)
    assert record["status"] == "error" and record["problem"] == "no final answer after 3 turns"
    assert "last turn" in client.sent[-1]["note"] and len(client.sent) == 2


def test_turn_without_tool_calls_gets_a_reminder():
    client = ScriptedClient([Turn([], text="I think it's New York.", usage=USAGE), turn(("final_answer", FINAL))])
    record = agent.answer("q", client, StubTools())
    assert record["status"] == "ok" and "final_answer" in client.sent[0]["note"]


def test_api_failure_is_raised_so_the_run_can_stop_and_resume():
    """A client failure is not written as a wrong answer: run_agent stops and a rerun retries the question."""
    client = ScriptedClient([turn(("search_clauses", {"query": "x"}))])  # send() raises: script exhausted
    with pytest.raises(RuntimeError, match="script exhausted"):
        agent.answer("q", client, StubTools())


def test_tool_failure_goes_back_to_the_model():
    class Broken(StubTools):
        def call(self, name, args):
            raise KeyError("boom")
    client = ScriptedClient([turn(("get_clause", {"chunk_id": 1})), turn(("final_answer", FINAL))])
    record = agent.answer("q", client, Broken())
    assert record["status"] == "ok" and "tool failed: KeyError" in client.sent[0]["results"][0][1]["error"]


def test_calls_per_turn_are_capped():
    many = [("search_clauses", {"query": str(i)}) for i in range(agent.MAX_CALLS_PER_TURN + 2)]
    client = ScriptedClient([turn(*many), turn(("final_answer", FINAL))])
    tools = StubTools()
    agent.answer("q", client, tools)
    assert len(tools.calls) == agent.MAX_CALLS_PER_TURN
    errors = [r.get("error") for _, r in client.sent[0]["results"]]
    assert errors.count(None) == agent.MAX_CALLS_PER_TURN and all(errors[agent.MAX_CALLS_PER_TURN:])


def test_no_call_turn_records_the_finish_reason():
    client = ScriptedClient([Turn([], usage=USAGE, finish_reason="MALFORMED_FUNCTION_CALL"),
                             turn(("final_answer", FINAL))])
    record = agent.answer("q", client, StubTools())
    assert record["trace"][0] == {"step": 1, "no_call": True, "finish_reason": "MALFORMED_FUNCTION_CALL", "text": ""}


def test_cost_ceiling():
    ceiling = agent.cost_ceiling_usd("gemini-3.5-flash-lite")
    assert 0.5 < ceiling < 3  # 15 turns of capped results plus 4 checks over 100 contracts; about $1.8
    assert agent.cost_ceiling_usd("unpriced-model") is None


def test_results_are_capped_with_a_note():
    rows = {"columns": ["t"], "rows": [["x" * 1000] for _ in range(100)], "truncated": False}
    out = cap(rows, max_chars=20_000)
    assert len(json.dumps(out)) <= 20_000 and 0 < len(out["rows"]) < 100 and "cut" in out
    assert cap({"rows": [[1]]}) == {"rows": [[1]]}


def test_quotes_not_in_their_contract_are_sent_back_once():
    fixed = {**FINAL, "citations": [{"doc_id": "c1", "quote": LAW}]}
    client = ScriptedClient([turn(("final_answer", FINAL)), turn(("final_answer", fixed))])
    problem = "quote not found in 'c1': 'This Agreement shall ...'"
    record = agent.answer("q", client, StubTools(quote_problems=[[problem]]))
    assert record["status"] == "ok" and record["steps"] == 2
    assert "not in the contract they cite" in client.sent[0]["results"][0][1]["error"]
    assert [t.get("quote_problems") for t in record["trace"]] == [[problem], []]


def test_after_one_retry_the_answer_is_accepted_with_its_problems_recorded():
    client = ScriptedClient([turn(("final_answer", FINAL)), turn(("final_answer", FINAL))])
    record = agent.answer("q", client, StubTools(quote_problems=[["p1"], ["p2"]]))
    assert record["status"] == "ok" and record["trace"][-1]["quote_problems"] == ["p2"]


def test_gemini_schema_has_no_const_refs_or_oneof():
    schema = gemini_schema(FinalAnswer.model_json_schema())
    text = json.dumps(schema)
    for key in ('"$ref"', '"$defs"', '"const"', '"oneOf"', '"discriminator"', '"exclusiveMinimum"'):
        assert key not in text
    options = schema["properties"]["answer"]["anyOf"]
    kinds = {o["properties"]["kind"]["enum"][0] for o in options}
    assert kinds == {"contracts", "yes_no", "governing_law", "date", "duration", "count", "not_found"}
    assert all("kind" in o["required"] for o in options)  # the tag can't be left out
    duration = next(o for o in options if o["properties"]["kind"]["enum"] == ["duration"])
    assert "successive" in duration["properties"]["value"]["anyOf"][0]["required"]
