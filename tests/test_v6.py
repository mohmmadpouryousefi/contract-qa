"""Check prompt c3, agent v6 (one check per condition) and the replay and diagnosis scripts: scripted models, no API
calls, no database."""

import hashlib
import importlib.util
import json
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import pytest
from test_checks import (
    CONSENT,
    TEMPLATE_PHRASES,
    Judge,
    LocalTools,
    ScriptedAgent,
    model_facing_text,
    phrases,
    turn,
)

from contract_qa import agent, checks
from contract_qa.checks import Checker
from contract_qa.questions import PREDICATES

ORDER = ["contract", "quote", "reason", "meets"]


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent.parent / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class C3Judge(Judge):
    """Judge, answering in c3's format: a quote and a reason for every contract."""

    def generate(self, contents, config):
        self.configs = [*getattr(self, "configs", []), config]
        response = super().generate(contents, config)
        verdicts = json.loads(response.text)["verdicts"]
        response.text = json.dumps({"verdicts": [
            {"contract": v["contract"], "quote": v["quote"] or "The closest passage.", "reason": "It says so.",
             "meets": v["meets"]} for v in verdicts]})
        return response


C3 = replace(checks.SETTINGS["v5"], check_version="c3")  # only the replay uses c3


def v6_tools(judge=None):
    t = LocalTools(Checker(judge or Judge()))
    t.begin("dev-A01", checks.SETTINGS["v6"])
    return t


def check(t, condition, criterion="requires consent", query="consent", **kw):
    return t.call("check_contracts", {"criterion": criterion, "query": query, "condition": condition, **kw})


# ---------- check prompt c3 ----------

def test_c3_asks_for_quote_then_reason_then_decision():
    item = checks.schema_for(["C1", "C2"], checks.SCHEMA_C3)["properties"]["verdicts"]["items"]
    assert list(item["properties"]) == item["propertyOrdering"] == item["required"] == ORDER
    assert item["properties"]["contract"]["enum"] == ["C1", "C2"]
    assert item["properties"]["quote"]["type"] == "string"  # always a quote, also for a "no"
    prompt = checks.SYSTEM_C3
    assert prompt.index("1. quote") < prompt.index("2. reason") < prompt.index("3. meets")
    assert "related topic" in prompt and "every part of the criterion" in prompt


def test_c3_and_v6_share_no_phrase_with_the_templates_and_name_no_category():
    c3 = "\n".join([checks.SYSTEM_C3, json.dumps(checks.SCHEMA_C3)])
    assert phrases(c3) & TEMPLATE_PHRASES == set()
    assert phrases(model_facing_text("v6")) & TEMPLATE_PHRASES == set()
    for category in PREDICATES:
        assert category.lower() not in c3.lower(), category


def test_c3_keeps_the_reason_and_the_quote_of_a_no_and_c2_does_not():
    judge = C3Judge()
    t = LocalTools(Checker(judge))
    t.begin("dev-A01", C3)
    t.check_contracts("requires consent", "consent fees")
    rows = {v["doc_id"]: v for v in t.qstate["checks"]["K1"]["verdicts"]}
    assert rows["a"]["status"] == "yes" and rows["a"]["reason"] == "It says so."
    assert rows["c"]["status"] == "no" and rows["c"]["quote"] == "The closest passage." and "quote_status" not in rows["c"]
    assert judge.configs[0].system_instruction == checks.SYSTEM_C3
    old = C3Judge()
    t = LocalTools(Checker(old))
    t.begin("dev-A01", checks.SETTINGS["v5"])
    t.check_contracts("requires consent", "consent fees")
    rows = {v["doc_id"]: v for v in t.qstate["checks"]["K1"]["verdicts"]}
    assert rows["c"]["quote"] is None and "reason" not in rows["a"]
    assert old.configs[0].system_instruction == checks.SYSTEM


# ---------- agent v6 ----------

def test_v6_answers_with_one_check_per_condition():
    client = ScriptedAgent([
        turn(("check_contracts", {"criterion": "requires consent", "query": "consent", "condition": 1})),
        turn(("check_contracts", {"criterion": "subject to change of control", "query": "control", "condition": 2})),
        turn(("final_answer_from_checks", {"kind": "contracts", "check_ids": ["K1", "K2"]})),
    ])
    t = LocalTools(Checker(Judge()))
    record = agent.answer("Which contracts ...?", client, t, version="v6", qid="dev-A01")
    assert record["status"] == "ok" and record["final"]["answer"]["doc_ids"] == ["a"]
    assert len(record["final"]["citations"]) == 2  # one quote per condition
    assert [c["condition"] for c in record["checks"].values()] == [1, 2]  # both cover contract a
    assert t.retrievals == [(8, "bm25"), (8, "bm25")]
    json.dumps(record)


def test_a_condition_is_judged_once():
    judge = Judge()
    t = v6_tools(judge)
    assert check(t, 1)["yes_doc_ids"] == ["a", "b"]
    n = len(judge.calls)
    for kw in ({}, {"doc_ids": ["a", "b"]}, {"criterion": "other words for consent"}):  # v5's A08 and C08
        assert "already checked (K1)" in check(t, 1, **kw)["error"]
    assert len(judge.calls) == n and list(t.qstate["checks"]) == ["K1"]
    assert check(t, 2, "subject to change of control", "control")["check_id"] == "K2"


def test_a_condition_whose_check_judged_nothing_can_be_checked_again():
    t = v6_tools()
    first = check(t, 1, query="zebra")
    assert first["judged"] == 0 and "recheck" not in first["note"]
    assert check(t, 1)["yes_doc_ids"] == ["a", "b"]
    assert "one check_id per condition" in t.answer_from_check_ids("contracts", ["K1", "K2"])["error"]
    assert t.answer_from_check_ids("count", ["K2"])["answer"] == {"kind": "count", "value": 2}


def test_v6_has_no_recheck_and_no_union():
    t = v6_tools()
    assert "bad arguments" in check(t, 1, recheck_no_match_of="K1")["error"]
    assert "bad arguments" in t.call("check_contracts", {"criterion": "x", "query": "consent"})["error"]
    check(t, 1)
    for bad in ([], "K1", [["K1", "K1"]]):
        assert "one check_id per condition" in t.answer_from_check_ids("contracts", bad)["error"]
    assert "one check_id per condition" in t.answer_from_check_ids("contracts", ["K1", "K1"])["error"]
    assert "unknown check ids" in t.answer_from_check_ids("contracts", ["K9"])["error"]
    text = model_facing_text("v6")
    assert "recheck" not in text and "recheck_no_match_of" in model_facing_text("v5")
    specs = {s["name"]: s["parameters"] for s in agent.tool_specs("v6")}
    assert list(specs) == [s["name"] for s in agent.tool_specs("v5")]
    assert specs["check_contracts"]["required"] == ["criterion", "query", "condition"]
    assert set(specs["final_answer_from_checks"]["properties"]) == {"kind", "check_ids"}


def test_v6_is_the_default_and_is_v5_apart_from_how_checks_are_combined():
    assert agent.AGENT_VERSION == "v6"
    v5, v6 = checks.SETTINGS["v5"], checks.SETTINGS["v6"]
    assert v6 == replace(v5, one_check_per_condition=True)  # same retrieval and check prompt: c3 wasn't kept
    assert all(s.check_version != "c3" for s in checks.SETTINGS.values())
    names = {"check_contracts", "final_answer_from_checks"}
    assert [s for s in agent.tool_specs("v6") if s["name"] not in names] == \
        [s for s in agent.tool_specs("v5") if s["name"] not in names]


# What the v1 to v5 models read, their cost ceiling and their check settings, hashed at commit 03617d0 (before v6).
FINGERPRINTS = {"v1": "a9d4ad6c9df6748e", "v2": "1cdbaa2c2330c571", "v3": "ac1873e1e71d1cd0",
                "v4": "b5c8fc8ec74ff0a1", "v5": "59c9d248e88cd229"}


@pytest.mark.parametrize("version", FINGERPRINTS)
def test_v1_to_v5_are_unchanged(version):
    parts = [agent.SYSTEM_PROMPTS[version], agent.tool_specs(version),
             agent.cost_ceiling_usd("gemini-3.5-flash-lite", version=version), agent.max_check_calls(100, version, 5)]
    if version in checks.SETTINGS:
        s = checks.SETTINGS[version]
        system, schema = checks.CHECK_PROMPTS[s.check_version]
        parts += [s.ranking, s.top_k, s.check_version, system, checks.schema_for(["C1", "C2"], schema)]
        assert not s.one_check_per_condition
    assert hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16] == FINGERPRINTS[version]


# ---------- replay and its scoring ----------

def recorded_check():
    t = LocalTools(Checker(Judge()))
    t.begin("dev-A01", checks.SETTINGS["v5"])
    t.check_contracts("requires consent", "consent fees")
    return t.end()["checks"]["K1"]


def test_a_replay_with_c3_sees_the_recorded_chunks_and_writes_c3_keys(tmp_path):
    rc = script("replay_check")
    recorded, cache = recorded_check(), tmp_path / "replay.jsonl"
    judge = rc.Counting(C3Judge(), ORDER)
    state = rc.replay(LocalTools(Checker(judge, cache_path=cache, run="0-replay")), "dev-A01", recorded, C3)
    new = state["checks"]["K1"]["verdicts"]
    assert [v.get("chunk_ids") for v in new] == [v.get("chunk_ids") for v in recorded["verdicts"]]
    assert judge.calls == judge.in_order == 3  # a, b, c; d has no matching chunk
    keys = [json.loads(json.loads(line)["key"]) for line in cache.read_text().splitlines()]
    assert {(k[0], k[2]) for k in keys} == {("0-replay", "c3")}


def test_a_replay_stops_before_any_call_if_a_chunk_differs():
    rc = script("replay_check")
    recorded, judge = recorded_check(), C3Judge()
    recorded["verdicts"][0]["chunk_ids"] = [999]
    with pytest.raises(SystemExit, match="recorded chunks"):
        rc.replay(LocalTools(Checker(judge)), "dev-A01", recorded, checks.SETTINGS["v5"])
    assert judge.calls == []


def test_diagnosis_counts_lost_answers_and_reads_only_its_question(tmp_path):
    dc = script("diagnose_checks")

    def rows(**status):
        return {d: {"status": s, "chunk_ids": [1]} for d, s in status.items()}
    before = rows(a="yes", b="yes", c="yes", d="no", e="yes")
    n = dc.compare(before, rows(a="yes", b="no", c="no", d="yes", e="error"), gold={"a", "b", "d", "e"})
    assert (n["wrong_before"], n["wrong_after"]) == (1, 0)
    assert (n["correct_before"], n["correct_after"], n["lost"], n["gained"]) == (3, 2, 2, 1)  # an error is a loss
    replay = tmp_path / "r.jsonl"
    replay.write_text("".join(json.dumps({
        "key": json.dumps(["0-replay", qid, "c3", "m", 5, "crit", "query", "a"]),
        "verdict": {"meets": meets, "quote": CONSENT, "reason": "r"}}) + "\n"
        for qid, meets in (("dev-A01", False), ("dev-A08", True))))
    got = dc.replay_verdicts(replay, "dev-A01", before)
    assert got["a"]["status"] == "no" and got["a"]["reason"] == "r"
    assert got["b"]["status"] == "not_judged"  # not in the file: neither an error nor a lost answer


def test_an_incomplete_question_is_named_and_left_out_of_the_totals():
    dc = script("diagnose_checks")
    n = Counter(wrong_before=8, wrong_after=5, correct_before=20, correct_after=19, lost=1)
    text = dc.totals({"dev-A01": n, "dev-A08": n, "dev-C08": None})
    assert "INCOMPLETE, left out of the totals: dev-C08" in text and "dev-A01, dev-A08" in text.splitlines()[0]
    assert "wrong yes 16 -> 10" in text and "correct yes 40 -> 38 (2 lost, 0 gained)" in text
    assert "INCOMPLETE" not in dc.totals({"dev-A01": n, "dev-A08": n})
    assert "wrong yes" not in dc.totals({"dev-C08": None, "dev-C03": None})


def test_a_stopped_replay_exits_with_a_failure_code_and_keeps_its_verdicts(tmp_path, monkeypatch, capsys):
    rc = script("replay_check")
    record = tmp_path / "dev_run0.jsonl"
    record.write_text(json.dumps({"qid": "dev-A01", "run": 0, "model": Judge.model, "agent_version": "v5",
                                  "check_batch": 1, "checks": {"K1": recorded_check()}}) + "\n")
    judge = Judge(fail_on="Fees are due")  # the API fails on contract c
    monkeypatch.setattr(rc, "GeminiClient", lambda model, sleep: judge)
    monkeypatch.setattr(rc.db, "reader_conn", lambda corpus: nullcontext())
    monkeypatch.setattr(rc, "Tools", lambda conn, checker=None: LocalTools(checker))
    args = ["replay_check.py", str(record), "dev-A01", "K1", "--batch", "1", "--check-version", "c3", "--workers", "1",
            "--yes"]
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit) as stopped:
        rc.main()
    assert stopped.value.code == 1 and "stopped" in capsys.readouterr().out
    assert (tmp_path / "dev_run0_replay_c3_b1.jsonl").read_text().strip()  # a and b are kept
    judge.fail_on = None
    rc.main()  # the same command resumes and finishes normally
    assert "calls made" in capsys.readouterr().out
