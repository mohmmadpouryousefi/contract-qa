"""The "fields only" baseline (notes/plan.md, "Systems compared", 2): answers from the extracted fields, with SQL.

No clause search, no model and no API call: every question is a fixed query on the fields table (db.py), which holds
the extractor's v2 run-1 output with its known errors. It shows what extraction alone gives.

- **What it can attempt:** questions whose every category has a field (CATEGORY_FIELDS). Governing Law, Expiration Date
  and Termination For Convenience do; the other categories, and the renewal and notice questions, don't. Those are
  "cannot_attempt", never scored 0.
- **It knows the question templates,** like the long-context baseline: it reads a question's template fields (type,
  categories, meta.place), not its text, and for a single-contract question it is given the contract (doc_id). So
  finding the contract is not measured: an upper bound for that part.
- **Values are used as extracted.** Review flags are not read; they mark values to check against the contract text,
  which this baseline can't do.
- **A field without a value** means the extractor found nothing: "not_found" for a single contract, not a member of a
  set. The citation is the extractor's own supporting quote; a "no" cites nothing.
"""

import time

import psycopg

from contract_qa.answers import FinalAnswer

VERSION = "v1"
MODEL = "none (extracted fields)"
CATEGORY_FIELDS = {"Governing Law": "governing_law", "Expiration Date": "expiration_date",
                   "Termination For Convenience": "termination_for_convenience"}
ZERO_USAGE = {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cost_usd": 0.0}

ONE = "SELECT value, quote FROM fields WHERE doc_id = %s AND field = %s"
TERMINATION = "SELECT doc_id, quote FROM fields WHERE field = 'termination_for_convenience' AND bool_value"
LAW = "SELECT doc_id, quote FROM fields WHERE field = 'governing_law' AND %s = ANY(places)"


def can_attempt(q: dict) -> bool:
    """Every category of the question has a field. A set or count question also needs a condition on it: a place for
    Governing Law; there is no template that asks which contracts have an expiration date."""
    if not set(q["categories"]) <= set(CATEGORY_FIELDS):
        return False
    if q["answer_kind"] in ("contracts", "count"):
        return "Expiration Date" not in q["categories"] and (
            "Governing Law" not in q["categories"] or "place" in q["meta"])
    return True


def answer_one(conn: psycopg.Connection, q: dict) -> dict:
    """A question about one contract: its field's value."""
    field = CATEGORY_FIELDS[q["categories"][0]]
    row = conn.execute(ONE, [q["doc_id"], field]).fetchone()
    if row is None:
        raise LookupError(f"{q['doc_id']} has no {field} row in this database")
    value, quote = row
    if value is None:
        return {"answer": {"kind": "not_found"}, "citations": []}
    cited = [{"doc_id": q["doc_id"], "quote": quote}] if quote and value is not False else []
    return {"answer": {"kind": q["answer_kind"], "value": value}, "citations": cited}


def answer_set(conn: psycopg.Connection, q: dict) -> dict:
    """A "which contracts" or "how many" question: the contracts that meet every condition, one query each."""
    met = [dict(conn.execute(LAW, [q["meta"]["place"]]).fetchall() if cat == "Governing Law"
                else conn.execute(TERMINATION).fetchall()) for cat in q["categories"]]
    members = sorted(set(met[0]).intersection(*met[1:]))
    citations = [{"doc_id": d, "quote": m[d]} for d in members for m in met if m[d]]
    answer = ({"kind": "count", "value": len(members)} if q["answer_kind"] == "count"
              else {"kind": "contracts", "doc_ids": members})
    return {"answer": answer, "citations": citations}


def record(conn: psycopg.Connection, q: dict, run: int) -> dict:
    """One scorer record (score.score_run). Deterministic, so one run is enough."""
    base = {"qid": q["qid"], "run": run, "model": MODEL, "baseline_version": VERSION, "problem": None}
    if not can_attempt(q):
        return {**base, "status": "cannot_attempt", "final": None}
    t0 = time.perf_counter()
    built = (answer_set if q["answer_kind"] in ("contracts", "count") else answer_one)(conn, q)
    final = FinalAnswer.model_validate(built).model_dump(mode="json")
    return {**base, "status": "ok", "final": final, "steps": 0,
            "usage": {**ZERO_USAGE, "wall_s": round(time.perf_counter() - t0, 4)}}
