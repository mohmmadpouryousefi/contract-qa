"""GeminiClient's retries, with a fake transport: no API calls, no waiting."""

import pytest
from google.genai import errors

from contract_qa import gemini


class FakeModels:
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def generate_content(self, model, contents, config):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def client_with(outcomes, monkeypatch):
    waits = []
    monkeypatch.setattr(gemini.time, "sleep", waits.append)
    c = gemini.GeminiClient(api_key="test")
    c.client = type("C", (), {"models": FakeModels(outcomes)})()
    return c, waits


def api_error(code):
    return errors.APIError(code, {"error": {"code": code, "message": "x", "status": "X"}})


def test_dropped_connections_and_timeouts_are_retried(monkeypatch):
    c, waits = client_with([gemini._http.ConnectError("[Errno 101] Network is unreachable"),
                            gemini._http.ReadTimeout("slow"), api_error(503), "ok"], monkeypatch)
    assert c.generate(["q"], None) == "ok"
    assert c.client.models.calls == 4 and waits == list(gemini.RETRY_WAITS[:3])


def test_retries_give_up_and_other_errors_are_not_retried(monkeypatch):
    c, waits = client_with([gemini._http.ConnectError("down")] * (len(gemini.RETRY_WAITS) + 1), monkeypatch)
    with pytest.raises(gemini._http.ConnectError):
        c.generate(["q"], None)
    assert waits == list(gemini.RETRY_WAITS)
    c, waits = client_with([api_error(400)], monkeypatch)
    with pytest.raises(errors.APIError):
        c.generate(["q"], None)
    assert waits == []
