import pytest

from contract_qa import usage_log


@pytest.fixture(autouse=True)
def usage_log_path(monkeypatch, tmp_path):
    """Fake API calls must never reach the real call log, nor a limit set in .env the tests."""
    path = tmp_path / "usage_log.jsonl"
    monkeypatch.setattr(usage_log, "LOG_PATH", path)
    monkeypatch.setenv(usage_log.LIMITS_ENV, "")
    return path
