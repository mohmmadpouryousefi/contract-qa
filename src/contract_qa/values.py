"""Turn CUAD's free-text value labels into scorable gold values, and match answers against them.

A label that can't be parsed by these committed rules is *skipped* with a reason (excluded from value
questions), never edited by hand. Matching accepts format differences only.
"""

import json
import re
from dataclasses import dataclass
from typing import Literal

from contract_extractor.evaluate import dates_match, law_places
from contract_extractor.gold import parse_date
from pydantic import BaseModel, Field

PERPETUAL = "perpetual"


class Duration(BaseModel):
    length: float = Field(gt=0, description="Number of units, e.g. 1 for one year")
    unit: Literal["day", "week", "month", "year"]
    # Required, no default: an answer that leaves it out is invalid (an error with a reason), not silently read as
    # a single period and marked wrong against "successive 1 year".
    successive: bool = Field(
        description="Required. True if the period repeats (renews for successive periods), false for a single "
                    "period; a notice period is always false")


@dataclass
class Gold:
    """A scorable gold value, or a skip with its reason."""
    value: object = None            # one alternative, or None if skipped
    alternatives: list | None = None  # every accepted value ("180 days / 6 months" accepts either)
    skip: str | None = None


def skipped(reason: str) -> Gold:
    return Gold(skip=reason)


def accepted(*values) -> Gold:
    return Gold(value=values[0], alternatives=list(values))


# ---------- durations (Renewal Term, Notice Period To Terminate Renewal) ----------

SUCCESSIVE_RE = re.compile(r"\bsucc?ess?i[vn]e\b")  # successive, sucessive, succesive, successine
WORD_NUMBER_RE = re.compile(r"\b[a-z]+(?:-[a-z]+)?\s*\((\d+(?:\.\d+)?)\)")  # "three (3)" -> "3"
DURATION_RE = re.compile(r"^(successive )?(\d+(?:\.\d+)?) (day|week|month|year)s?$")


def parse_duration(text: str) -> Duration | None:
    """'successive 1 year' -> Duration(1, year, successive); '60) days' -> Duration(60, day); else None."""
    t = text.lower().replace("(", " (").strip()
    t = WORD_NUMBER_RE.sub(r"\1", t)
    t = re.sub(r"[()]", " ", t)
    t = SUCCESSIVE_RE.sub("successive", t)
    t = " ".join(t.split())
    m = DURATION_RE.match(t)
    if not m:
        return None
    return Duration(length=float(m.group(2)), unit=m.group(3), successive=bool(m.group(1)))


def renewal_gold(raw: str | None) -> Gold:
    if raw is None or raw.strip() in ("", "[]"):
        return skipped("no answer")
    t = raw.strip().lower()
    if t == PERPETUAL:
        return accepted(PERPETUAL)
    if re.search(r"[;,/]", t):
        return skipped("several values")
    if re.match(r"^\d+ (succ?ess?i[vn]e )?\d", t):  # "3 successive 1 year", "10 1 years": a renewal count
        return skipped("renewal count")
    d = parse_duration(t)
    return accepted(d) if d else skipped("unparsed")


def notice_gold(raw: str | None) -> Gold:
    if raw is None or raw.strip() in ("", "[]"):
        return skipped("no answer")
    t = raw.strip()
    if ";" in t:  # "60 days; 180 days": different periods (e.g. per party); no single answer
        return skipped("several values")
    parts = [parse_duration(p) for p in t.split("/")]  # "180 days / 6 months": either is accepted
    if not all(parts):
        return skipped("unparsed")
    if any(p.successive for p in parts):
        return skipped("unparsed")
    return accepted(*parts)


def to_base(d: Duration) -> tuple[float, str]:
    """Exact conversions only: weeks -> days, years -> months. Days and months are never equated."""
    if d.unit == "week":
        return d.length * 7, "day"
    if d.unit == "year":
        return d.length * 12, "month"
    return d.length, d.unit


def durations_match(gold: Duration | str, pred: Duration | str) -> bool:
    if isinstance(gold, str) or isinstance(pred, str):
        return gold == pred
    (g, gu), (p, pu) = to_base(gold), to_base(pred)
    return gu == pu and abs(g - p) < 1e-9 and gold.successive == pred.successive


# ---------- dates (Expiration Date) ----------

def expiration_gold(raw: str | None) -> Gold:
    if raw is None or raw.strip() in ("", "[]"):
        return skipped("no answer")
    if raw.strip().lower() == PERPETUAL:
        return accepted(PERPETUAL)
    d = parse_date(raw)
    if d is None:
        return skipped("unparsed")
    return accepted(d)


def two_digit_year(raw: str) -> bool:
    m = re.search(r"/(\d+)\s*$", raw.split(";")[0])
    return bool(m) and len(m.group(1)) == 2


FILING_DATE_RES = [re.compile(r"_(\d{4})\d{4}_"), re.compile(r"_\d{2}_\d{2}_(\d{4})-")]


def filing_year(doc_id: str) -> int | None:
    """EDGAR filing year from a CUAD file name: 'X_20200123_S-4A_...' or 'X_06_08_2020-EX-10.16-...'."""
    for pattern in FILING_DATE_RES:
        m = pattern.search(doc_id)
        if m:
            return int(m.group(1))
    return None


def reference_year(doc_id: str, agreement_raw: str | None, effective_raw: str | None) -> int | None:
    """Earliest known year of the contract: agreement date, effective date or filing date."""
    years = [d["year"] for d in (parse_date(r) for r in (agreement_raw, effective_raw) if r) if d]
    years += [y for y in [filing_year(doc_id)] if y]
    return min(years) if years else None


def suspect_century(raw: str, gold_date, ref_year: int | None) -> bool:
    """The known 1934-vs-2034 issue: a two-digit year whose converted year falls before the contract's
    reference year. Logged, not fixed; such labels are left out of value questions."""
    return (two_digit_year(raw) and ref_year is not None
            and isinstance(gold_date, dict) and gold_date["year"] < ref_year)


def date_answer_matches(gold, pred) -> bool:
    """gold/pred: {'year','month','day'} or 'perpetual'. Partial-date rule: compare the parts the gold has."""
    if isinstance(pred, BaseModel):
        pred = pred.model_dump()
    return dates_match(gold, pred)


# ---------- governing law ----------

MAX_PLACE_WORDS = 3  # "papua new guinea"; longer tokens are not places ("united nations convention on ...")


def law_gold(raw: str | None) -> Gold:
    if raw is None:
        return skipped("no answer")
    places = law_places(raw)
    if not places:
        return skipped("redacted or empty")
    if any(len(p.split()) > MAX_PLACE_WORDS for p in places):
        return skipped("not a place")
    if len(places) > 1:  # different laws for different matters, or typos ("New York; Massachussets")
        return skipped("several places")
    return accepted(raw.strip())


def law_place_set(raw: str | None) -> set[str] | None:
    """The places of a governing-law label for set filters ("contracts governed by New York law"), or None if
    the label can't be used (redacted, not a place)."""
    if raw is None:
        return None
    places = law_places(raw)
    if not places or any(len(p.split()) > MAX_PLACE_WORDS for p in places):
        return None
    return places


def laws_match(gold: str, pred: str) -> bool:
    g, p = law_places(gold), law_places(pred)
    return bool(g) and g == p


# ---------- canonical forms, for run-to-run comparison ----------

def canonical_duration(value) -> str:
    if isinstance(value, str):
        return value
    base = to_base(value)
    return json.dumps([base[0], base[1], value.successive])
