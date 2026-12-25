"""The contract-qa command, with a stub client and agent (no API calls, no database)."""

from contextlib import nullcontext

import pytest

from contract_qa import agent, cli

RECORD = {"status": "ok", "problem": None, "trace": [], "steps": 2, "api_calls": 2,
          "final": {"answer": {"kind": "governing_law", "value": "England"},
                    "citations": [{"doc_id": "a", "quote": "English law governs."}]},
          "usage": {"input_tokens": 1, "output_tokens": 1, "thinking_tokens": 0, "cost_usd": 0.001, "wall_s": 1}}


def test_the_command_asks_the_default_agent_and_prints_its_citations(monkeypatch, capsys):
    asked = {}

    def answer(question, client, tools, version, qid):
        asked.update(question=question, version=version, batch=tools.checker.batch)
        return RECORD
    monkeypatch.setattr(cli, "GeminiClient", lambda model, sleep: None)
    monkeypatch.setattr(cli.db, "reader_conn", lambda corpus: nullcontext())
    monkeypatch.setattr(cli.agent, "answer", answer)
    monkeypatch.setattr("sys.argv", ["contract-qa", "Which law governs X?"])
    cli.main()
    assert asked == {"question": "Which law governs X?", "version": agent.AGENT_VERSION, "batch": 5}
    out = capsys.readouterr().out
    assert "England" in out and "English law governs." in out


def test_the_command_needs_a_question(monkeypatch):
    monkeypatch.setattr("sys.argv", ["contract-qa"])
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 2
