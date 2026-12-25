"""A cost limit for a run (--max-cost of scripts/run_agent.py and run_baseline.py).

GeminiClient asks the Budget before every request and reports the usage of every response, so a run stops at the first
request after its total reached the limit. The total starts at what the run's files say was already spent, so a resumed
run doesn't start again at zero. Requests already running are finished and paid for: the total can pass the limit by
one request per worker.
"""

import json
import threading
from pathlib import Path

from contract_extractor.pricing import cost_usd


class CostLimitReached(RuntimeError):
    """The run's total reached --max-cost; nothing more was sent."""


class Budget:
    """limit None: only counts. spent: what the run's files already cost. Safe to use from several threads."""

    def __init__(self, model: str, limit: float | None = None, spent: float = 0.0):
        if limit is not None and not limit > 0:
            raise ValueError(f"the cost limit must be above 0, got {limit}")
        if limit is not None and cost_usd({"model": model, "input_tokens": 1, "output_tokens": 1,
                                           "thinking_tokens": 0}) is None:
            raise ValueError(f"no price known for {model!r}, so a cost limit can't be kept")
        self.model, self.limit, self.spent = model, limit, spent
        self._lock = threading.Lock()

    @property
    def reached(self) -> bool:
        return self.limit is not None and self.spent >= self.limit

    def check(self) -> None:
        """Before a request: raise if the limit is reached."""
        if self.reached:
            raise CostLimitReached(f"this run has cost ${self.spent:.4f}, the limit is ${self.limit:.2f}")

    def add(self, usage_metadata) -> None:
        """After a response: count it (a Gemini usage_metadata, or None)."""
        u = usage_metadata
        if u is None:
            return
        cost = cost_usd({"model": self.model, "input_tokens": u.prompt_token_count or 0,
                         "output_tokens": u.candidates_token_count or 0,
                         "thinking_tokens": u.thoughts_token_count or 0}) or 0.0
        with self._lock:
            self.spent += cost


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def contracts_cost(path: Path) -> float:
    """What a baseline run's contract file cost."""
    return sum(r["usage"]["cost_usd"] or 0.0 for r in _rows(path))


def agent_run_cost(records_path: Path, checks_path: Path, unsaved_path: Path) -> float:
    """What an agent run cost, from its files:
    - the question records, whose usage includes the verdicts they used;
    - cached verdicts no record used (a question that was interrupted, or worded its check differently when resumed);
    - the turns of interrupted questions, which are in neither file (unsaved_path, written when a run stops)."""
    records = _rows(records_path)
    used = {(r["qid"], c["criterion"], c["query"], v["doc_id"])
            for r in records for c in (r.get("checks") or {}).values() for v in c["verdicts"]}
    total = sum(r["usage"]["cost_usd"] or 0.0 for r in records)
    for key, verdict in {e["key"]: e["verdict"] for e in _rows(checks_path)}.items():
        _run, qid, _version, _model, _batch, criterion, query, doc_id = json.loads(key)
        if (qid, criterion, query, doc_id) not in used:
            total += verdict["usage"].get("cost_usd") or 0.0
    return total + sum(r["cost_usd"] for r in _rows(unsaved_path))
