"""The local API call counter, with fake transports: no API calls."""

import json
import threading
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from google.genai import errors
from test_budget import models, run  # noqa: F401  (models is a fixture)
from test_checks import LocalTools
from test_gemini import api_error, client_with
from test_v6 import script

from contract_qa import gemini, usage_log

MODEL = gemini.DEFAULT_MODEL
PER_DAY = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
PER_MINUTE = "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"


def quota_error(*ids):
    return errors.ClientError(429, {"error": {"code": 429, "message": "x", "status": "RESOURCE_EXHAUSTED", "details": [
        {"@type": "type.googleapis.com/google.rpc.Help", "links": []},
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": i} for i in ids]}]}})


def lines(path):
    """The logged attempts; the first line of the log is the start of the counting."""
    first, *rest = (json.loads(x) for x in path.read_text().splitlines())
    assert first["event"] == usage_log.COUNTING_STARTED and all("event" not in e for e in rest)
    return rest


def write(path, *entries, started=datetime(2026, 1, 1, tzinfo=UTC)):
    """entries: (time, result, quota_ids)"""
    start = json.dumps({"time": started.isoformat(), "event": usage_log.COUNTING_STARTED}) + "\n"
    path.write_text(start + "".join(json.dumps({"time": t.isoformat(), "model": MODEL, "result": r, "quota_ids": q}) + "\n"
                            for t, r, q in entries))


def calls_today(path, n):
    write(path, *[(datetime.now(UTC), "ok", [])] * n)


def hhmm(t):
    return f"{t.astimezone(usage_log.LOCAL_TZ):%H:%M}"


def unknown(started):
    return f"left: unknown (counting started at {hhmm(started)})"


def test_every_attempt_is_one_line(monkeypatch, usage_log_path):
    c, _ = client_with([gemini._http.ConnectError("down"), quota_error(PER_MINUTE, PER_DAY), api_error(503), "ok"],
                       monkeypatch)
    assert c.generate(["secret question"], None) == "ok"
    log = lines(usage_log_path)
    assert [(e["result"], e.get("quota_ids")) for e in log] == [
        ("ConnectError", None), (429, [PER_MINUTE, PER_DAY]), (503, None), ("ok", None)]
    assert all(e["model"] == MODEL and datetime.fromisoformat(e["time"]).utcoffset() == timedelta(0) for e in log)
    assert "secret" not in usage_log_path.read_text()


@pytest.mark.parametrize("error", [api_error(400), ValueError("bad response"), KeyboardInterrupt()])
def test_errors_that_are_not_retried_are_logged_and_raised(monkeypatch, usage_log_path, error):
    c, _ = client_with([error], monkeypatch)
    if isinstance(error, KeyboardInterrupt):
        def interrupted(**kwargs):
            raise error
        c.client.models.generate_content = interrupted
    with pytest.raises(type(error)):
        c.generate(["q"], None)
    assert len(lines(usage_log_path)) == 1


def test_a_logging_error_never_stops_a_run(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(usage_log, "LOG_PATH", tmp_path / "missing" / "log.jsonl")
    c, _ = client_with([api_error(503), "ok"], monkeypatch)
    assert c.generate(["q"], None) == "ok"
    assert capsys.readouterr().err.count("not counted") == 2


def test_an_unreadable_log_doesnt_stop_a_run(monkeypatch, tmp_path):
    monkeypatch.setattr(usage_log, "LOG_PATH", tmp_path)  # a directory
    assert usage_log.before_run(MODEL, 1).startswith("WARNING: API calls today: left: unknown")
    usage_log.record(MODEL)


@pytest.mark.parametrize("details", [None, "text", [], {}, {"error": "x"}, {"error": {"details": [None, {}]}},
                                     {"error": {"details": [{"violations": [None, {}]}]}}])
def test_an_unexpected_error_body_is_still_logged(usage_log_path, details):
    error = api_error(429)
    error.details = details
    usage_log.record(MODEL, error)
    assert [(e["result"], "quota_ids" in e) for e in lines(usage_log_path)] == [(429, False)]


def test_threads_lose_no_lines(usage_log_path):
    threads = [threading.Thread(target=lambda: [usage_log.record(MODEL) for _ in range(50)]) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(lines(usage_log_path)) == 800


def test_the_day_starts_at_midnight_in_los_angeles(usage_log_path):
    midnight = datetime(2026, 12, 25, 8, tzinfo=UTC)
    write(usage_log_path, (midnight - timedelta(seconds=1), 429, [PER_DAY]), (midnight, "ok", []),
          (midnight + timedelta(hours=23), 503, []), (midnight + timedelta(hours=24), "ok", []))
    with usage_log_path.open("a") as f:
        f.write('{"time": "2026-12-25T1\n[1]\n')  # damaged lines are skipped
    u = usage_log.usage_today(MODEL, midnight + timedelta(hours=1))
    assert (u.calls, u.failed, u.limit, u.left, u.daily_errors) == (2, 1, 500, 498, [])
    other = usage_log.usage_today("other", midnight)
    assert other.left is None and "no daily limit known" in other.left_text


def test_counting_started_is_recorded_once(usage_log_path):
    assert usage_log.read_log().started is None
    usage_log.start_counting()
    started = usage_log.read_log().started
    assert abs(datetime.now(UTC) - started) < timedelta(minutes=1)
    usage_log.start_counting()
    usage_log.record(MODEL)
    assert len(lines(usage_log_path)) == 1 and usage_log.read_log().started == started


def test_left_is_unknown_if_counting_started_after_the_day_began(usage_log_path):
    midnight = datetime(2026, 12, 25, 8, tzinfo=UTC)
    now = midnight + timedelta(hours=5)
    for started, left, text in ((midnight, 499, "left: 499"),
                                (midnight + timedelta(minutes=5), None, "left: unknown (counting started at 09:05)")):
        write(usage_log_path, (now, "ok", []), started=started)
        u = usage_log.usage_today(MODEL, now)
        assert (u.calls, u.left, u.left_text) == (1, left, text)
    # The next quota day is counted from its beginning.
    assert usage_log.usage_today(MODEL, now + timedelta(days=1)).left == 500


def test_a_daily_quota_error_decides_before_the_start_of_counting(usage_log_path):
    now = datetime(2026, 12, 25, 13, tzinfo=UTC)
    write(usage_log_path, (now, 429, [PER_DAY]), started=now)
    u = usage_log.usage_today(MODEL, now)
    assert (u.calls, u.left, u.left_text) == (1, 0, "left: 0 (daily quota error at 14:00)")
    # Yesterday's error doesn't count.
    assert usage_log.usage_today(MODEL, now + timedelta(days=1)).left == 500


@pytest.mark.parametrize("now, reset", [
    ("2026-12-25T07:59+00:00", "2026-12-25T09:00+01:00"),
    ("2026-12-25T08:00+00:00", "2026-12-26T09:00+01:00"),
    ("2026-03-15T12:00+00:00", "2026-03-16T08:00+01:00"),  # summer time in the US, not yet in Vienna
    ("2026-03-08T09:00+00:00", "2026-03-09T08:00+01:00"),  # the day the US changes: 23 hours long
    ("2026-07-01T12:00+00:00", "2026-07-02T09:00+02:00")])
def test_next_reset_in_vienna_time(now, reset):
    assert usage_log.next_reset(datetime.fromisoformat(now)).isoformat(timespec="minutes") == reset


def test_a_daily_quota_error_means_none_left(usage_log_path):
    now = datetime.now(UTC)
    write(usage_log_path, (now, 429, [PER_MINUTE]))
    assert usage_log.usage_today(MODEL).left == 499
    write(usage_log_path, (now, 429, [PER_MINUTE, PER_DAY]))
    assert usage_log.usage_today(MODEL).left == 0
    assert "WARNING" in usage_log.before_run(MODEL, 1)


def test_limits_are_configurable(monkeypatch):
    monkeypatch.setenv(usage_log.LIMITS_ENV, f"{MODEL}=1000, other=20")
    assert usage_log.daily_limits() == {MODEL: 1000, "other": 20}
    for bad in ("1000", f"{MODEL}=many", "=5"):
        monkeypatch.setenv(usage_log.LIMITS_ENV, bad)
        with pytest.raises(ValueError, match="expected model=number"):
            usage_log.daily_limits()


def test_quota_script(monkeypatch, usage_log_path, capsys):
    quota = script("quota")

    def row():
        assert run(quota, monkeypatch) == 0
        out = capsys.readouterr().out
        return next(x for x in out.splitlines() if x.startswith(MODEL)).split(maxsplit=4)[1:], out

    cells, out = row()  # no log yet: this run starts the counting
    assert cells == ["0", "0", "500", unknown(usage_log.read_log().started)]
    assert "Daily quota errors today: none" in out
    calls_today(usage_log_path, 2)
    assert row()[0] == ["2", "0", "500", "left: 498"]
    now = datetime.now(UTC)
    for start in (now, now - timedelta(days=3)):
        write(usage_log_path, (now, "ok", []), (now, 429, [PER_DAY]), started=start)
        cells, out = row()
        assert cells == ["2", "1", "500", f"left: 0 (daily quota error at {hhmm(now)})"] and PER_DAY in out


def test_run_agent_prints_the_calls_left_and_warns(models, monkeypatch, tmp_path, usage_log_path, capsys):  # noqa: F811
    ra = script("run_agent")
    questions = tmp_path / "q.jsonl"
    questions.write_text("".join(json.dumps({"qid": f"dev-{t}01", "corpus": "dev", "type": t, "categories": c,
                                             "text": "Which?"}) + "\n" for t, c in (("B", ["X"]), ("C", ["X", "Y"]))))
    args = ["--questions", str(questions), "--run", "1", "--check-batch", "5"]  # expected: 7 + (5 + 2 * 20) = 52
    for made, left, warned in ((448, 52, False), (449, 51, True)):
        calls_today(usage_log_path, made)
        assert run(ra, monkeypatch, *args) == 0
        out = capsys.readouterr().out
        assert "about 52 API calls" in out and f"limit 500, left: {left};" in out
        assert ("WARNING" in out) == warned and ("worst case (190) doesn't" in out) != warned

    now = datetime.now(UTC)
    write(usage_log_path, (now, "ok", []), started=now)
    assert run(ra, monkeypatch, *args) == 0
    out = capsys.readouterr().out
    assert f"WARNING: API calls today: 1 counted, limit 500, {unknown(now)}" in out and "fit" not in out
    write(usage_log_path, *[(now, "ok", [])] * 460, started=now)  # can't fit, whatever was made before
    assert run(ra, monkeypatch, *args) == 0
    assert "52 API calls expected, at most 40 left" in capsys.readouterr().out
    write(usage_log_path, (now, 429, [PER_DAY]), started=now)
    assert run(ra, monkeypatch, *args) == 0
    out = capsys.readouterr().out
    assert "left: 0 (daily quota error" in out and "52 API calls expected, 0 left" in out
    assert models.calls == 0
    calls_today(usage_log_path, 449)

    # With --yes the warning doesn't refuse the run, and the run's own calls are counted.
    monkeypatch.setattr(ra.db, "reader_conn", lambda corpus: nullcontext())
    monkeypatch.setattr(ra, "Tools", lambda conn, checker=None: LocalTools(checker))
    assert run(ra, monkeypatch, *args, "--yes") == 0
    assert "WARNING" in capsys.readouterr().out and models.calls > 0
    assert usage_log.usage_today(MODEL).calls == 449 + models.calls


def test_run_baseline_prints_the_calls_left_and_warns(models, monkeypatch, tmp_path, usage_log_path, capsys):  # noqa: F811
    rb = script("run_baseline")
    docs = ["a", "b", "c"]
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "data/processed/split.json").write_text(json.dumps({"dev": docs}))
    monkeypatch.setattr(rb.cuad, "load_contracts", lambda: [SimpleNamespace(doc_id=d, txt_path=d) for d in docs])
    monkeypatch.setattr(rb.cuad, "read_text", lambda path: "text")
    for made, left, warned in ((497, 3, False), (498, 2, True)):
        calls_today(usage_log_path, made)
        assert run(rb, monkeypatch, "--run", "2") == 0
        out = capsys.readouterr().out
        assert f"limit 500, left: {left};" in out and ("WARNING" in out) == warned

    now = datetime.now(UTC)
    write(usage_log_path, (now, "ok", []), started=now)
    assert run(rb, monkeypatch, "--run", "2") == 0
    assert f"WARNING: API calls today: 1 counted, limit 500, {unknown(now)}" in capsys.readouterr().out
    write(usage_log_path, (now, 429, [PER_DAY]), started=now)
    assert run(rb, monkeypatch, "--run", "2") == 0
    out = capsys.readouterr().out
    assert "left: 0 (daily quota error" in out and "WARNING: about 3 API calls expected, 0 left" in out
    assert models.calls == 0
