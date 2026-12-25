"""--max-cost: the run scripts with a fake transport under the real GeminiClient. No API calls; every fake response
costs $0.30 (1M input tokens)."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from google.genai import types
from test_baseline import TEXT, verdicts
from test_checks import LocalTools
from test_v6 import script

from contract_qa import gemini
from contract_qa.budget import Budget, agent_run_cost

PRICE = 0.30


class FakeModels:
    """Plays the agent (one check, then the answer from it), the judge (always yes) and the baseline's reader."""

    def __init__(self):
        self.calls = 0

    def generate_content(self, model, contents, config):
        self.calls += 1
        text = call = None
        if config.tools:
            name, args = ("check_contracts", {"criterion": "requires consent", "query": "consent fees", "condition": 1})
            if len(contents) > 1:
                name, args = "final_answer_from_checks", {"kind": "contracts", "check_ids": ["K1"]}
            call = types.FunctionCall(name=name, args=args)
        elif "verdicts" in config.response_json_schema["properties"]:
            text = json.dumps({"verdicts": [{"contract": "C1", "meets": True, "quote": "consent"}]})
        else:
            text = json.dumps(verdicts())
        part = types.Part(function_call=call) if call else types.Part(text=text)
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))],
            usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=1_000_000,
                                                                      candidates_token_count=0))


@pytest.fixture
def models(monkeypatch, tmp_path):
    fake = FakeModels()
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(gemini.genai, "Client", lambda api_key: SimpleNamespace(models=fake))
    monkeypatch.chdir(tmp_path)
    return fake


def run(module, monkeypatch, *args):
    """main()'s exit code (0 if it returned)."""
    monkeypatch.setattr("sys.argv", ["script", *args])
    try:
        module.main()
    except SystemExit as e:
        return e.code
    return 0


def test_run_agent_stops_at_the_limit_and_resumes_with_a_higher_one(models, monkeypatch, tmp_path, capsys):
    ra = script("run_agent")
    monkeypatch.setattr(ra.db, "reader_conn", lambda corpus: nullcontext())
    monkeypatch.setattr(ra, "Tools", lambda conn, checker=None: LocalTools(checker))
    questions = tmp_path / "q.jsonl"
    questions.write_text("".join(json.dumps({"qid": f"dev-A0{i}", "corpus": "dev", "type": "A", "categories": ["X"],
                                             "text": "Which?"}) + "\n"
                                 for i in (1, 2)))
    args = ["--questions", str(questions), "--run", "1", "--check-batch", "1", "--check-workers", "1", "--yes"]
    out = tmp_path / f"data/runs/agent__{gemini.DEFAULT_MODEL}__v6"
    files = [out / f"dev_run1{x}.jsonl" for x in ("", "_checks", "_unsaved")]

    # A question is 5 calls ($1.50): 2 turns and 3 judged contracts. The 7th call takes the total to $2.10.
    assert run(ra, monkeypatch, *args, "--max-cost", "2") == 1
    text = capsys.readouterr().out
    assert "CostLimitReached" in text and "higher --max-cost" in text and models.calls == 7
    assert [json.loads(x)["qid"] for x in files[0].read_text().splitlines()] == ["dev-A01"]
    assert json.loads(files[2].read_text()) == {"qid": "dev-A02", "cost_usd": pytest.approx(PRICE)}  # its first turn
    assert agent_run_cost(*files) == pytest.approx(7 * PRICE)

    # The same command counts what the files already cost: it sends nothing and fails again.
    assert run(ra, monkeypatch, *args, "--max-cost", "2") == 1
    assert "spent so far $2.1000" in capsys.readouterr().out and models.calls == 7
    assert len(files[2].read_text().splitlines()) == 1

    # A higher limit finishes; the verdict already paid for is not bought again.
    assert run(ra, monkeypatch, *args, "--max-cost", "10") == 0
    assert models.calls == 7 + 4 and "run total $3.3000" in capsys.readouterr().out
    assert agent_run_cost(*files) == pytest.approx(11 * PRICE)


def test_verdicts_no_record_used_are_counted(tmp_path):
    records, cache, unsaved = (tmp_path / x for x in ("r.jsonl", "c.jsonl", "u.jsonl"))
    assert agent_run_cost(records, cache, unsaved) == 0
    record = {"qid": "q1", "usage": {"cost_usd": 1.0},
              "checks": {"K1": {"criterion": "x", "query": "y", "verdicts": [{"doc_id": "a"}]}}}
    records.write_text(json.dumps(record) + "\n")
    cache.write_text("".join(json.dumps({"key": json.dumps([1, qid, "c2", "m", 5, crit, "y", "a"]),
                                         "verdict": {"usage": {"cost_usd": 0.25}}}) + "\n"
                             for qid, crit in (("q1", "x"), ("q1", "first wording"), ("q2", "x"))))
    assert agent_run_cost(records, cache, unsaved) == pytest.approx(1.5)  # q1's x is in the record already


def test_run_baseline_stops_at_the_limit_and_resumes_with_a_higher_one(models, monkeypatch, tmp_path, capsys):
    rb = script("run_baseline")
    docs = ["a", "b", "c"]
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "data/processed/split.json").write_text(json.dumps({"dev": docs}))
    (tmp_path / "data/questions").mkdir()
    (tmp_path / f"data/questions/dev_{rb.QUESTIONS_VERSION}.jsonl").write_text("")
    monkeypatch.setattr(rb.cuad, "load_contracts", lambda: [SimpleNamespace(doc_id=d, txt_path=d) for d in docs])
    monkeypatch.setattr(rb.cuad, "read_text", lambda path: TEXT)
    args = ["--run", "2", "--yes", "--max-cost"]
    assert "Cost limit reached" in run(rb, monkeypatch, *args, "0.5")  # a message as exit code: status 1
    assert models.calls == 2
    assert "Cost limit reached" in run(rb, monkeypatch, *args, "0.5") and models.calls == 2
    assert "spent so far $0.6000" in capsys.readouterr().out
    assert run(rb, monkeypatch, *args, "5") == 0 and models.calls == 3


def test_a_limit_needs_a_positive_amount_and_a_known_price():
    for bad in (0, -1, float("nan")):
        with pytest.raises(ValueError, match="above 0"):
            Budget(gemini.DEFAULT_MODEL, bad)
    with pytest.raises(ValueError, match="no price"):
        Budget("some-model", 1)
    Budget("some-model").check()  # without a limit nothing is refused
