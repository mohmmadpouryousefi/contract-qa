"""check_contracts and final_answer_from_checks (agent v3) with scripted models: no API calls, no database."""

import json
import re
import threading
import time
from types import SimpleNamespace

import pytest
from contract_extractor.verify import normalize

from contract_qa import agent, checks
from contract_qa.agent import ToolCall, Turn
from contract_qa.answers import FinalAnswer
from contract_qa.checks import CheckAPIError, Checker
from contract_qa.gemini import gemini_schema
from contract_qa.questions import NOTICE_SET, PREDICATES, RENEWAL_SET, VALUE_TEMPLATES
from contract_qa.tools import Tools

CONSENT = "Neither party may assign this Agreement without the prior written consent of the other party."
CONTROL = "A change of control of a party shall require the other party's consent."
CHUNKS = {  # doc_id -> its chunks; chunk_id = 10 * contract number + ord
    "a": ["1. Term. The term is five years.", f"2. Assignment. {CONSENT}", f"3. Control. {CONTROL}"],
    "b": [f"1. Assignment. {CONSENT}"],
    "c": ["1. Payment. Fees are due monthly.", "2. Notices. Notices go by mail."],
    "d": ["1. Scope. The supplier makes widgets only."],
}
TEXTS = {d: " ".join(c) for d, c in CHUNKS.items()}
USAGE = SimpleNamespace(prompt_token_count=1000, candidates_token_count=100, thoughts_token_count=None)


class Judge:
    """A scripted check model: a contract meets the criterion if a passage contains the criterion's last word; the
    quote is that passage, or a forced quote for some labels."""
    model = "gemini-3.5-flash-lite"

    def __init__(self, forced_quotes=None, drop=(), text=None, fail=False, fail_on=None, delay=0.0):
        self.calls, self.forced, self.drop, self.text, self.fail = [], forced_quotes or {}, set(drop), text, fail
        self.fail_on, self.delay, self.lock, self.running, self.most = fail_on, delay, threading.Lock(), 0, 0

    def generate(self, contents, config):
        prompt = contents[0]
        with self.lock:
            self.running += 1
            self.most = max(self.most, self.running)
        try:
            time.sleep(self.delay)
            if self.fail or (self.fail_on and self.fail_on in prompt):
                raise RuntimeError("429 quota")
        finally:
            with self.lock:
                self.running -= 1
        self.calls.append(prompt)
        word = re.search(r"Criterion: .*?(\w+)\s*$", prompt.splitlines()[0]).group(1).lower()
        verdicts = []
        for label, body in re.findall(r'<contract label="(C\d+)">(.*?)</contract>', prompt, re.DOTALL):
            if label in self.drop:
                continue
            passage = next((x.strip() for x in re.findall(r"<passage>(.*?)</passage>", body, re.DOTALL)
                            if word in x.lower()), None)
            quote = self.forced.get(label, passage)
            verdicts.append({"contract": label, "meets": passage is not None, "quote": quote if passage else None})
        return SimpleNamespace(text=self.text if self.text is not None else json.dumps({"verdicts": verdicts}),
                               usage_metadata=USAGE)


class LocalTools(Tools):
    """Tools over CHUNKS instead of a database: a chunk matches if it has a query word."""

    def __init__(self, checker):
        super().__init__(None, checker)
        self.retrievals = []  # (k, ranking) of every top_chunks call

    def corpus_doc_ids(self):
        return sorted(TEXTS)

    def contract_texts(self):
        return {d: normalize(t) for d, t in TEXTS.items()}  # normalized, as Tools.contract_texts

    def top_chunks(self, query, doc_ids, k=checks.TOP_K, ranking="ts_rank"):
        self.retrievals.append((k, ranking))
        words = [w.lower() for w in re.findall(r"\w+", query)]
        out = {}
        for d in doc_ids:
            chunks = [{"chunk_id": 10 * (ord(d) - 96) + i, "ord": i, "text": x}
                      for i, x in enumerate(CHUNKS[d]) if any(w in x.lower() for w in words)]
            if chunks:
                out[d] = chunks[:k]
        return out


def tools_with(judge, **kw):
    t = LocalTools(Checker(judge, **kw))
    t.begin("dev-A01")
    return t


def test_every_contract_is_judged_and_no_match_is_reported_separately():
    judge = Judge()
    t = tools_with(judge)
    out = t.check_contracts("requires consent", "assign consent fees")
    assert out["check_id"] == "K1" and out["contracts"] == 4 and out["judged"] == 3
    assert out["yes_doc_ids"] == ["a", "b"] and out["no"] == 1 and out["no_match_doc_ids"] == ["d"]
    assert len(judge.calls) == 3  # one per judged contract; d is not sent
    verdicts = {v["doc_id"]: v for v in t.qstate["checks"]["K1"]["verdicts"]}
    assert verdicts["d"] == {"doc_id": "d", "status": "no_match"}
    assert verdicts["a"]["quote_status"] == "verified" and verdicts["a"]["chunk_ids"] == [11, 12]
    assert t.qstate["calls"] == 3 and t.qstate["usage"]["input_tokens"] == 3000


def test_a_failed_quote_is_marked_and_kept():
    t2 = tools_with(Judge(forced_quotes={"C1": "Assignment needs nothing at all, says the made-up quote."}))
    out = t2.check_contracts("requires consent", "consent")
    assert out["yes"] == 2 and out["quotes_not_found"] == 2
    final = t2.answer_from_checks("contracts", [["K1"]])
    assert final["citations"][0]["quote"].startswith("Assignment needs nothing")  # kept: the scorer counts it
    t3 = tools_with(Judge(forced_quotes={"C1": "The supplier makes widgets only."}))  # verbatim, but in d
    t3.check_contracts("requires consent", "consent", doc_ids=["b"])
    v = t3.qstate["checks"]["K1"]["verdicts"][0]
    assert v["quote_status"] == "not_found" and v["quote_in"] == ["d"]


def test_intersection_union_and_count_are_done_in_code():
    t = tools_with(Judge())
    t.check_contracts("requires consent", "consent", doc_ids=["b", "c"])       # K1: b
    t.check_contracts("requires consent", "assign", doc_ids=["a"])           # K2: a
    t.check_contracts("subject to change of control", "control")             # K3: a
    final = t.answer_from_checks("contracts", [["K1", "K2"], ["K3"]])
    FinalAnswer.model_validate(final)
    assert final["answer"] == {"kind": "contracts", "doc_ids": ["a"]}
    assert final["citations"] == [{"doc_id": "a", "quote": CHUNKS["a"][1]}, {"doc_id": "a", "quote": CHUNKS["a"][2]}]
    assert t.answer_from_checks("count", [["K1", "K2"]])["answer"] == {"kind": "count", "value": 2}
    assert "unknown check ids" in t.answer_from_checks("contracts", [["K9"]])["error"]
    assert "error" in t.answer_from_checks("contracts", [])


def test_recheck_no_match_and_the_check_limit():
    t = tools_with(Judge())
    t.check_contracts("requires consent", "consent")
    out = t.check_contracts("makes widgets", "widgets", recheck_no_match_of="K1")  # K1's no_match: c, d
    assert out["contracts"] == 2 and out["judged"] == 1 and out["yes_doc_ids"] == ["d"]
    assert out["no_match_doc_ids"] == ["c"]
    t.check_contracts("x", "fees")
    t.check_contracts("x", "fees")
    assert "at most" in t.check_contracts("x", "fees")["error"]
    assert "no check" in tools_with(Judge()).check_contracts("x", "fees", recheck_no_match_of="K7")["error"]


def test_a_resumed_question_does_not_pay_twice_but_runs_do(tmp_path):
    cache = tmp_path / "dev_run1_checks.jsonl"
    first = Judge()
    t = tools_with(first, cache_path=cache, run=1)
    t.check_contracts("requires consent", "consent")
    cost = t.end()["usage"]["cost_usd"]
    again = Judge()
    t = tools_with(again, cache_path=cache, run=1)
    t.check_contracts("requires consent", "consent")
    state = t.end()
    assert again.calls == [] and state["usage"]["cost_usd"] == cost and state["cached_calls"] == 2
    assert all(v.get("cached") for v in state["checks"]["K1"]["verdicts"] if v["status"] != "no_match")
    run2 = Judge()
    tools_with(run2, cache_path=cache, run=2).check_contracts("requires consent", "consent")
    assert len(run2.calls) == 2  # another run is judged again: runs stay independent


def test_batches_map_labels_back_and_a_missing_verdict_is_an_error():
    judge = Judge(drop={"C2"})
    t = tools_with(judge, batch=2)
    out = t.check_contracts("requires consent", "consent")  # a, b in one call
    assert len(judge.calls) == 1 and out["yes_doc_ids"] == ["a"] and out["failed"] == 1
    v = {v["doc_id"]: v for v in t.qstate["checks"]["K1"]["verdicts"]}
    assert v["b"]["status"] == "error" and v["b"]["error"] == "no verdict for this contract"
    assert t.qstate["calls"] == 1


def test_an_invalid_response_is_recorded_not_raised():
    t = tools_with(Judge(text="not json"))
    out = t.check_contracts("requires consent", "consent")
    assert out["failed"] == 2 and out["yes"] == 0
    assert t.qstate["checks"]["K1"]["verdicts"][0]["error"].startswith("invalid response")


# ---------- in the agent loop ----------

class ScriptedAgent:
    model = "gemini-3.5-flash-lite"

    def __init__(self, turns):
        self.turns, self.sent, self.started = list(turns), [], None

    def start(self, system, question, tools):
        self.started = {"system": system, "tools": [t["name"] for t in tools]}
        return self, self.turns.pop(0)

    def send(self, results, note=None):
        self.sent.append(results)
        return self.turns.pop(0)


def turn(*calls):
    return Turn([ToolCall(n, a, id=str(i)) for i, (n, a) in enumerate(calls)],
                usage={"input_tokens": 500, "output_tokens": 50, "thinking_tokens": 0})


def test_v3_answers_from_checks_and_records_every_verdict():
    client = ScriptedAgent([
        turn(("check_contracts", {"criterion": "requires consent", "query": "consent"})),
        turn(("final_answer_from_checks", {"kind": "contracts", "conditions": [["K5"]]})),  # a wrong id: sent back
        turn(("final_answer_from_checks", {"kind": "contracts", "conditions": [["K1"]]})),
    ])
    t = LocalTools(Checker(Judge()))
    record = agent.answer("Which contracts require consent to assign?", client, t, version="v3", qid="dev-A01")
    assert record["status"] == "ok" and record["final"]["answer"]["doc_ids"] == ["a", "b"]
    assert "unknown check ids" in client.sent[1][0][1]["error"]
    assert record["steps"] == 3 and record["check_calls"] == 2 and record["api_calls"] == 5
    assert record["usage"]["input_tokens"] == 3 * 500 + 2 * 1000
    assert record["usage"]["cost_usd"] == pytest.approx((3500 * 0.30 + 350 * 2.50) / 1e6)
    assert len(record["checks"]["K1"]["verdicts"]) == 4
    assert client.started["tools"][-3:] == ["check_contracts", "final_answer", "final_answer_from_checks"]
    json.dumps(record)


def test_an_api_failure_inside_a_check_stops_the_run():
    client = ScriptedAgent([turn(("check_contracts", {"criterion": "requires consent", "query": "consent"}))])
    with pytest.raises(CheckAPIError):
        agent.answer("q", client, LocalTools(Checker(Judge(fail=True))), version="v3", qid="dev-A01")


def test_v2_keeps_its_four_tools_and_prompt():
    assert [t["name"] for t in agent.tool_specs("v2")] == ["query_contracts", "search_clauses", "get_clause",
                                                           "final_answer"]
    assert "check_contracts" not in agent.SYSTEM_PROMPTS["v2"]
    assert agent.max_check_calls(100, "v2") == 0 and agent.max_check_calls(100, "v3", batch=5) == 80
    assert agent.cost_ceiling_usd("gemini-3.5-flash-lite", version="v3") > \
        agent.cost_ceiling_usd("gemini-3.5-flash-lite", version="v2")


def test_each_call_limits_labels_and_a_lone_verdict_counts():
    class Recording(Judge):
        def generate(self, contents, config):
            self.configs = [*getattr(self, "configs", []), config]
            return super().generate(contents, config)
    judge = Recording()
    tools_with(judge, batch=2).check_contracts("requires consent", "consent")
    enum = judge.configs[0].response_json_schema["properties"]["verdicts"]["items"]["properties"]["contract"]["enum"]
    assert enum == ["C1", "C2"] and "enum" not in checks.SCHEMA["properties"]["verdicts"]["items"]["properties"][
        "contract"]
    odd = Judge(text=json.dumps({"verdicts": [{"contract": "Contract 1", "meets": True, "quote": CONSENT}]}))
    out = tools_with(odd).check_contracts("requires consent", "consent", doc_ids=["b"])
    assert out["yes_doc_ids"] == ["b"]


def test_a_repeated_check_in_one_question_is_paid_once():
    t = tools_with(Judge())
    t.check_contracts("requires consent", "consent")
    t.check_contracts("requires consent", "consent")  # same criterion and query: cached, not counted again
    state = t.end()
    assert state["calls"] == 2 and state["usage"]["input_tokens"] == 2000 and "counted" not in state


# ---------- v4 ----------

def phrases(text: str, n: int = 3) -> set[str]:
    words = re.findall(r"[a-z0-9']+", text.lower().replace("\u2019", "'"))
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


TEMPLATE_PHRASES = set().union(*(phrases(t) for t in [*PREDICATES.values(), RENEWAL_SET, NOTICE_SET,
                                                       *(t for _, t in VALUE_TEMPLATES.values())]))


def model_facing_text(version: str) -> str:
    specs = agent.tool_specs(version)
    system, schema = checks.CHECK_PROMPTS[checks.SETTINGS[version].check_version]
    return "\n".join([agent.SYSTEM_PROMPTS[version], system, json.dumps(schema), json.dumps(specs),
                      json.dumps([gemini_schema(t["parameters"]) for t in specs])])


def test_v4_prompt_and_tools_share_no_phrase_with_the_question_templates():
    """No 3 consecutive words of a question predicate or template appear in what the v4 model reads (prompt, tool
    specs as sent to Gemini, the check prompt); v3's examples did (the test would have caught them)."""
    assert phrases(model_facing_text("v4")) & TEMPLATE_PHRASES == set()
    assert phrases(model_facing_text("v3")) & TEMPLATE_PHRASES  # v3's example criterion, the C03-style example
    v4 = model_facing_text("v4").lower()
    for gone in ["new york", "accuray", "limitation of liability", "change of control", "distribution agreement",
                 "assign assignment"]:
        assert gone not in v4, gone
    assert "arbitration" in v4 and "force majeure" in v4


def test_v4_is_v3_with_only_the_examples_changed():
    assert {"v3", "v4", "v5"} <= agent.CHECK_VERSIONS
    assert [t["name"] for t in agent.tool_specs("v4")] == [t["name"] for t in agent.tool_specs("v3")]
    assert len(agent.SYSTEM_PROMPTS["v4"]) - len(agent.SYSTEM_PROMPTS["v3"]) < 0  # two examples shortened
    assert "New York" in json.dumps(agent.tool_specs("v3")) and "change of control" in agent.SYSTEM_PROMPTS["v3"]
    with pytest.raises(AssertionError, match="exactly once"):
        agent.edited({"a": "x x"}, [("x", "y")])


def test_calls_run_in_parallel_and_the_cache_is_written_by_the_main_thread(tmp_path, monkeypatch):
    judge = Judge(delay=0.05)
    checker = Checker(judge, cache_path=tmp_path / "c.jsonl", run=1, workers=3)
    writers = []
    store = checker._store
    monkeypatch.setattr(checker, "_store", lambda k, v: (writers.append(threading.current_thread()), store(k, v)))
    t = LocalTools(checker)
    t.begin("dev-A01")
    out = t.check_contracts("requires party", "party fees supplier term")  # all 4 contracts match
    assert out["judged"] == 4 and len(judge.calls) == 4
    assert 1 < judge.most <= 3
    assert writers and all(w is threading.main_thread() for w in writers)
    assert len((tmp_path / "c.jsonl").read_text().splitlines()) == 4
    assert [v["doc_id"] for v in t.qstate["checks"]["K1"]["verdicts"]] == ["a", "b", "c", "d"]


@pytest.mark.parametrize("workers", [1, 4])
def test_a_failed_call_saves_the_finished_verdicts_then_raises(tmp_path, workers):
    cache = tmp_path / "c.jsonl"
    failing = Judge(fail_on="Fees are due", delay=0.02)  # contract c's call fails
    t = LocalTools(Checker(failing, cache_path=cache, run=1, workers=workers))
    t.begin("dev-A01")
    with pytest.raises(CheckAPIError, match="429"):
        t.check_contracts("requires party", "party fees supplier term")
    saved = {json.loads(json.loads(line)["key"])[-1] for line in cache.read_text().splitlines()}
    assert "c" not in saved and {"a", "b"} <= saved  # d too if it started before the cancel (a race; either is fine)
    if workers == 4:
        assert saved == {"a", "b", "d"}  # all four ran at once: every finished call is saved
    resumed = Judge()
    t = LocalTools(Checker(resumed, cache_path=cache, run=1, workers=workers))
    t.begin("dev-A01")
    assert t.check_contracts("requires party", "party fees supplier term")["judged"] == 4
    assert len(resumed.calls) == 4 - len(saved)  # only what is missing is paid again


# ---------- v5: BM25 and 8 chunks in check_contracts only ----------

def test_bm25_ranks_a_rare_word_above_common_words():
    from contract_qa import bm25
    n, df = 1000, {"convenien": 5, "parti": 900, "agreement": 950}
    rare = bm25.score({"convenien": 1}, dl=40, avgdl=40, df=df, n=n)
    common = bm25.score({"parti": 4, "agreement": 3}, dl=40, avgdl=40, df=df, n=n)
    assert rare > common > 0
    assert bm25.idf(n, 5) > bm25.idf(n, 900) > 0
    assert bm25.score({"parti": 2}, dl=20, avgdl=40, df=df, n=n) > bm25.score({"parti": 2}, dl=80, avgdl=40, df=df,
                                                                                n=n)  # shorter chunk wins


def run_version(version, checker):
    client = ScriptedAgent([
        turn(("check_contracts", {"criterion": "requires consent", "query": "consent"})),
        turn(("final_answer_from_checks", {"kind": "contracts", "conditions": [["K1"]]})),
    ])
    t = LocalTools(checker)
    record = agent.answer("Which contracts require consent to assign?", client, t, version=version, qid="dev-A01")
    return t, record, client


@pytest.mark.parametrize(("version", "k", "ranking"), [("v3", 5, "ts_rank"), ("v4", 5, "ts_rank"),
                                                       ("v5", 8, "bm25")])
def test_each_version_retrieves_with_its_own_ranking_and_chunk_count(version, k, ranking):
    t, record, _ = run_version(version, Checker(Judge()))
    assert t.retrievals == [(k, ranking)] and record["status"] == "ok"
    spec = next(s for s in agent.tool_specs(version) if s["name"] == "check_contracts")["description"]
    assert f"code takes the {k} passages" in spec


def test_v5_changes_only_the_check_retrieval():
    assert agent.AGENT_VERSION == "v5"
    assert agent.SYSTEM_PROMPTS["v5"] == agent.SYSTEM_PROMPTS["v4"]
    v4, v5 = agent.tool_specs("v4"), agent.tool_specs("v5")
    assert [s for s in v5 if s["name"] != "check_contracts"] == [s for s in v4 if s["name"] != "check_contracts"]
    c4, c5 = (next(s for s in specs if s["name"] == "check_contracts") for specs in (v4, v5))
    assert c5["parameters"] == c4["parameters"]
    assert c5["description"] == c4["description"].replace("the 5 passages", "the 8 passages")
    assert checks.SETTINGS["v4"] == checks.Settings("ts_rank", 5, "c1") == checks.SETTINGS["v3"]
    assert checks.SETTINGS["v5"] == checks.Settings("bm25", 8, "c2")
    assert phrases(model_facing_text("v5")) & TEMPLATE_PHRASES == set()
    assert agent.cost_ceiling_usd("gemini-3.5-flash-lite", version="v5") > \
        agent.cost_ceiling_usd("gemini-3.5-flash-lite", version="v4")


def test_v4_and_v5_verdicts_never_share_a_cache_key(tmp_path):
    cache = tmp_path / "checks.jsonl"
    v4_judge, v5_judge = Judge(), Judge()
    run_version("v4", Checker(v4_judge, cache_path=cache, run=0))
    _, record, _ = run_version("v5", Checker(v5_judge, cache_path=cache, run=0))  # same run, qid, criterion, query
    assert len(v4_judge.calls) == 2 and len(v5_judge.calls) == 2  # v5 found none of v4's verdicts
    assert record["check_calls_cached"] == 0
    keys = [json.loads(json.loads(line)["key"]) for line in cache.read_text().splitlines()]
    assert len(keys) == 4 and len({json.dumps(k) for k in keys}) == 4
    assert sorted({k[2] for k in keys}) == ["c1", "c2"]
    again = Judge()
    run_version("v5", Checker(again, cache_path=cache, run=0))
    assert again.calls == []  # v5 resumes from its own verdicts
