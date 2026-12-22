"""Score structured final answers against the derived gold. No LLM judge; format differences only.

Inputs: questions (Question.to_json() dicts), the corpus contracts, and prediction records
    {"qid": str, "run": int, "status": "ok" | "error" | "cannot_attempt", "final": FinalAnswer dict | None,
     "usage": {"input_tokens", "output_tokens", "thinking_tokens", "cost_usd", "wall_s"}}
"error" scores as a wrong answer; "cannot_attempt" (e.g. fields-only on a category it has no field for) is
excluded and counted, not scored 0.
"""

import json
from itertools import combinations

import numpy as np
import pandas as pd
from contract_extractor.verify import check_quote, normalize
from pydantic import ValidationError
from rapidfuzz import fuzz

from contract_qa import values as V
from contract_qa.answers import FinalAnswer
from contract_qa.cuad import Contract, find_all, gold_spans, key, normalized_text

# Citation thresholds. PROVISIONAL: set on dev runs and committed before the test corpus is run.
MIN_INSIDE_SHARE = 0.5      # share of a citation's characters that must fall inside gold spans
MAX_CITATION_CHARS = 2000   # longer citations (whole sections) never count as correct

# Metric groups, reported separately and never pooled (plan: "Report per question type")
GROUPS = {"A": "A", "B-yes_no": "B-yes_no", "C-set": "C-set", "C-count": "C-count"}


def group_of(subtype: str) -> str:
    if subtype.startswith("B-") and subtype != "B-yes_no":
        return "B-value"
    if subtype.startswith("D-"):
        return "D"
    return GROUPS[subtype]


# ---------- citations ----------

def locate(quote: str | None, text_norm: str) -> tuple[str, list[tuple[int, int]]]:
    """(status, spans in normalized text). Status as verify.check_quote: verified, near, not_found, no_quote.
    A verified quote may occur several times; every occurrence is returned."""
    status, _ = check_quote(quote, text_norm)
    if status == "verified":
        return status, find_all(text_norm, normalize(quote))
    if status == "near":
        al = fuzz.partial_ratio_alignment(normalize(quote), text_norm)
        return status, [(al.dest_start, al.dest_end)]
    return status, []


def merge(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def inside(span: tuple[int, int], gold: list[tuple[int, int]]) -> int:
    """Characters of span that fall inside the (merged) gold spans."""
    s, e = span
    return sum(max(0, min(e, ge) - max(s, gs)) for gs, ge in gold)


def span_correct(span: tuple[int, int], gold: list[tuple[int, int]]) -> bool:
    length = span[1] - span[0]
    if length <= 0 or length > MAX_CITATION_CHARS:
        return False
    hit = inside(span, gold)
    return hit > 0 and hit / length >= MIN_INSIDE_SHARE


# ---------- answers ----------

def set_scores(gold: set[str], pred: set[str]) -> dict:
    tp = len(gold & pred)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else float(not pred)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    if not gold and not pred:
        p = r = f1 = 1.0
    return {"precision": p, "recall": r, "f1": f1, "exact": float(gold == pred), "tp": tp,
            "fp": len(pred - gold), "fn": len(gold - pred)}


# Doc IDs are long CUAD file names; they are matched on the extractor's join key (lowercase letters and digits
# only), so a case or spacing slip in an ID is a format difference, not a wrong contract.

def keys(doc_ids) -> set[str]:
    return {key(d) for d in doc_ids}


def predicted_set(answer, ignore: set[str]) -> set[str]:
    """Keys of the predicted contracts, minus ignored ones (ignore given as keys)."""
    if answer is not None and answer.kind == "contracts":
        return keys(answer.doc_ids) - ignore
    return set()  # not_found, wrong kind or error: an empty answer


def value_correct(q: dict, answer) -> bool:
    if answer is None:
        return False
    kind, gold = q["answer_kind"], q["gold"]
    if q["type"] == "D":
        return answer.kind == "not_found"
    if kind == "yes_no":
        pred = answer.value if answer.kind == "yes_no" else (False if answer.kind == "not_found" else None)
        return pred == gold["value"]
    if kind == "count":
        return answer.kind == "count" and answer.value == gold["value"]
    if answer.kind != kind:
        return False
    if kind == "governing_law":
        return any(V.laws_match(alt, answer.value) for alt in gold["alternatives"])
    if kind == "date":
        return any(V.date_answer_matches(alt, answer.value) for alt in gold["alternatives"])
    if kind == "duration":
        return any(V.durations_match(alt if isinstance(alt, str) else V.Duration(**alt), answer.value)
                   for alt in gold["alternatives"])
    raise ValueError(f"unknown answer kind {kind}")


def gold_docs(q: dict) -> set[str]:
    """Keys of the contracts whose clauses a correct citation may quote."""
    if q["type"] == "D":
        return set()
    if q["answer_kind"] == "contracts":
        return keys(q["gold"]["doc_ids"])
    if q["answer_kind"] == "count":
        return keys(q["meta"].get("members", []))
    if q["answer_kind"] == "yes_no" and not q["gold"]["value"]:
        return set()
    return {key(q["doc_id"])}


def parse_final(record: dict):
    """(FinalAnswer or None, problem). An invalid final answer scores as an error."""
    if record.get("status") != "ok" or record.get("final") is None:
        return None, record.get("status", "missing")
    try:
        return FinalAnswer.model_validate(record["final"]), None
    except ValidationError as e:
        return None, f"invalid: {e.errors()[0]['msg']}"


def score_record(q: dict, record: dict, contracts: dict[str, Contract]) -> dict:
    final, problem = parse_final(record)
    answer = final.answer if final else None
    usage = record.get("usage") or {}
    row = {"qid": q["qid"], "run": record.get("run", 1), "type": q["type"], "subtype": q["subtype"],
           "group": group_of(q["subtype"]), "status": record.get("status", "missing"), "problem": problem,
           "answer_kind": answer.kind if answer else None,
           **{k: usage.get(k) for k in ("input_tokens", "output_tokens", "thinking_tokens", "cost_usd", "wall_s")}}
    if row["status"] == "cannot_attempt":
        return row

    by_key = {key(d): c for d, c in contracts.items()}
    ignore = keys(q["gold"].get("ignore", []))
    if q["answer_kind"] == "contracts" and q["type"] != "D":
        pred = predicted_set(answer, ignore)
        row.update(set_scores(keys(q["gold"]["doc_ids"]), pred))
        row["correct"] = row["exact"]
        returned_correct = pred & keys(q["gold"]["doc_ids"])
    else:
        row["correct"] = float(value_correct(q, answer))
        returned_correct = gold_docs(q) if row["correct"] and q["answer_kind"] != "count" else set()
    row["abstained"] = float(answer is not None and answer.kind == "not_found" and q["type"] != "D")
    row["hallucinated"] = float(q["type"] == "D" and not row["correct"] and answer is not None)

    # citations
    allowed, n, located, fabricated, correct_n, cited_ok = gold_docs(q), 0, 0, 0, 0, set()
    for c in final.citations if final else []:
        k = key(c.doc_id)
        if k in ignore:
            continue  # gold unknown for this contract: neither right nor wrong
        n += 1
        contract = by_key.get(k)
        if contract is None:
            fabricated += 1
            continue
        _, spans = locate(c.quote, normalized_text(contract.txt_path))
        if not spans:
            fabricated += 1
            continue
        located += 1
        if k in allowed:
            gold = merge(gold_spans(contract, q["categories"]))
            if any(span_correct(s, gold) for s in spans):
                correct_n += 1
                cited_ok.add(k)
    with_spans = {k for k in returned_correct if k in by_key and gold_spans(by_key[k], q["categories"])}
    row.update({"citations": n, "located": located, "fabricated": fabricated, "correct_citations": correct_n,
                "false_citations": n if q["type"] == "D" else n - correct_n,
                "cite_recall_num": len(with_spans & cited_ok), "cite_recall_den": len(with_spans)})
    row["final"] = json.dumps(final.answer.model_dump(mode="json")) if final else None
    return row


def score_run(questions: list[dict], records: list[dict], contracts: dict[str, Contract]) -> pd.DataFrame:
    """One row per (question, run). Questions without a record count as errors."""
    if len(keys(contracts)) != len(contracts):
        raise ValueError("doc IDs of the corpus are not unique by key(); ID matching would be ambiguous")
    by_key = {(r["qid"], r.get("run", 1)): r for r in records}
    runs = sorted({r.get("run", 1) for r in records}) or [1]
    rows = []
    for q in questions:
        for run in runs:
            rows.append(score_record(q, by_key.get((q["qid"], run), {"qid": q["qid"], "run": run,
                                                                     "status": "missing"}), contracts))
    return pd.DataFrame(rows)


# ---------- summaries ----------

def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """Per group and subtype: the metric of that type, citation precision and recall, abstentions.
    Means over attempted (question, run); citation precision and recall are pooled over citations within the
    subtype. Subtypes the system couldn't attempt at all stay in the table with their counts only."""
    out = []
    for (group, subtype), everything in rows.groupby(["group", "subtype"]):
        g = everything[everything.status != "cannot_attempt"]
        rec = {"group": group, "subtype": subtype, "questions": everything.qid.nunique(),
               "attempted_runs": len(g), "cannot_attempt_runs": int(len(everything) - len(g))}
        if g.empty:  # reported as "can't attempt", not scored 0 and not left out
            out.append(rec)
            continue
        rec.update({"errors": int((g.status != "ok").sum()), "correct": g.correct.mean()})
        if group in ("A", "C-set"):
            rec.update({"f1": g.f1.mean(), "precision": g.precision.mean(), "recall": g.recall.mean()})
        if group == "D":
            rec["hallucination_rate"] = g.hallucinated.mean()
        else:
            rec["abstained"] = g.abstained.mean()
        cites = g.citations.sum()
        rec["citation_precision"] = g.correct_citations.sum() / cites if cites else np.nan
        rec["fabricated_citations"] = int(g.fabricated.sum())
        den = g.cite_recall_den.sum()
        rec["citation_recall"] = g.cite_recall_num.sum() / den if den else np.nan
        out.append(rec)
    return pd.DataFrame(out)


def cost_summary(rows: pd.DataFrame) -> dict:
    """Cost and latency per question run: total, p50 and p95."""
    out = {}
    for col in ("cost_usd", "wall_s", "input_tokens", "output_tokens", "thinking_tokens"):
        x = pd.to_numeric(rows[col], errors="coerce").dropna()
        if len(x):
            out[col] = {"total": float(x.sum()), "p50": float(x.quantile(0.5)), "p95": float(x.quantile(0.95))}
    return out


# ---------- run-to-run comparison ----------

def same_answer(q: dict, a, b) -> bool:
    """True if the scorer's matching rules treat two answers (Answer models or None) as the same."""
    if a is None or b is None:
        return a is None and b is None
    kind = q["answer_kind"]
    if kind == "contracts":
        ignore = keys(q["gold"].get("ignore", []))
        return predicted_set(a, ignore) == predicted_set(b, ignore)
    if kind == "yes_no":
        def yn(x):
            return x.value if x.kind == "yes_no" else (False if x.kind == "not_found" else x.kind)
        return yn(a) == yn(b)
    if a.kind != b.kind:
        return False
    if a.kind == "not_found":
        return True
    if a.kind == "governing_law":
        return V.law_places(a.value) == V.law_places(b.value)
    if a.kind == "duration":
        return V.canonical_duration(a.value) == V.canonical_duration(b.value)
    return a.model_dump(mode="json") == b.model_dump(mode="json")


def stable(q: dict, answers: list) -> bool:
    """Every pair of runs gives the same answer (pairwise, as in the extractor)."""
    return all(same_answer(q, a, b) for a, b in combinations(answers, 2))


def stability(questions: list[dict], records: list[dict]) -> pd.DataFrame:
    """Per question: stable across all its runs (attempted runs only)."""
    by_q: dict[str, list] = {}
    for r in records:
        if r.get("status") == "cannot_attempt":
            continue
        final, _ = parse_final(r)
        by_q.setdefault(r["qid"], []).append(final.answer if final else None)
    rows = [{"qid": q["qid"], "group": group_of(q["subtype"]), "runs": len(by_q[q["qid"]]),
             "stable": stable(q, by_q[q["qid"]])} for q in questions if q["qid"] in by_q]
    return pd.DataFrame(rows)


# ---------- paired bootstrap over questions ----------

def question_scores(rows: pd.DataFrame, metric: str = "correct") -> pd.Series:
    """Per-question mean over runs of one metric (e.g. "f1" for set questions); cannot_attempt excluded."""
    return rows[rows.status != "cannot_attempt"].groupby("qid")[metric].mean()


def paired_bootstrap(systems: list[pd.Series], n: int = 2000, seed: int = 0) -> dict:
    """95% bootstrap CIs for the mean per-question score, resampling *questions*, the same draws for every
    system (paired), as the extractor's bootstrap_micro_f1 resamples contracts. Only questions every system
    attempted are used. Returns {"questions": k, "versions": [(mean, lo, hi)], "diffs": {(i, j): (mean_j -
    mean_i, lo, hi)}}."""
    common = sorted(set.intersection(*(set(s.dropna().index) for s in systems)))
    x = np.stack([s.reindex(common).to_numpy(float) for s in systems])  # (systems, questions)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(common), size=(n, len(common)))
    samples = x[:, draws].mean(axis=2)  # (systems, n)

    def ci(v: np.ndarray) -> tuple[float, float]:
        lo, hi = np.percentile(v, [2.5, 97.5])
        return float(lo), float(hi)

    point = x.mean(axis=1)
    return {
        "questions": len(common),
        "versions": [(float(point[i]), *ci(samples[i])) for i in range(len(systems))],
        "diffs": {(i, j): (float(point[j] - point[i]), *ci(samples[j] - samples[i]))
                  for i in range(len(systems)) for j in range(i + 1, len(systems))},
    }
