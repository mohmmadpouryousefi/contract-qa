import pytest

from contract_qa import values as V
from contract_qa.values import Duration


def d(length, unit, successive=False):
    return Duration(length=length, unit=unit, successive=successive)


@pytest.mark.parametrize("raw, expected", [
    ("successive 1 year", d(1, "year", True)),
    ("Successive 1 year", d(1, "year", True)),
    ("successine 1 year", d(1, "year", True)),   # typos in CUAD labels are format differences
    ("sucessive 1 year", d(1, "year", True)),
    ("succesive 1 year", d(1, "year", True)),
    ("successive 5 year", d(5, "year", True)),
    ("successive 12 months", d(12, "month", True)),
    ("1 year", d(1, "year")),
    ("12 months", d(12, "month")),
    ("0.5 year", d(0.5, "year")),
    ("three (3) years", d(3, "year")),
    ("perpetual", "perpetual"),
    ("Perpetual", "perpetual"),
])
def test_renewal_parsed(raw, expected):
    g = V.renewal_gold(raw)
    assert g.skip is None and g.value == expected


@pytest.mark.parametrize("raw, reason", [
    ("3 successive 1 year", "renewal count"),
    ("10 successive 1 year", "renewal count"),
    ("10 1 years", "renewal count"),
    ("5 years; 2 years", "several values"),
    ("4 years, 6 months", "several values"),
    ("7/22/2019; 7/22/2022", "several values"),
    ("perpetual, 11/15/2014", "several values"),
    (None, "no answer"),
    ("[]", "no answer"),
])
def test_renewal_skipped(raw, reason):
    assert V.renewal_gold(raw).skip == reason


def test_notice():
    assert V.notice_gold("30 days").value == d(30, "day")
    assert V.notice_gold("60) days").value == d(60, "day")  # stray parenthesis
    assert V.notice_gold("6 weeks").value == d(6, "week")
    both = V.notice_gold("180 days / 6 months")
    assert both.alternatives == [d(180, "day"), d(6, "month")]
    assert V.notice_gold("60 days; 180 days").skip == "several values"
    assert V.notice_gold("[]").skip == "no answer"


def test_durations_match_exact_conversions_only():
    assert V.durations_match(d(1, "year", True), d(12, "month", True))
    assert V.durations_match(d(6, "week"), d(42, "day"))
    assert V.durations_match(d(0.5, "year"), d(6, "month"))
    assert not V.durations_match(d(180, "day"), d(6, "month"))      # days and months never equated
    assert not V.durations_match(d(1, "year", True), d(1, "year"))  # repeated vs one renewal
    assert not V.durations_match(d(1, "year"), "perpetual")
    assert V.durations_match("perpetual", "perpetual")


def test_expiration():
    assert V.expiration_gold("12/31/14").value == {"year": 2014, "month": 12, "day": 31}
    assert V.expiration_gold("[]/[]/2016").value == {"year": 2016, "month": None, "day": None}
    assert V.expiration_gold("Perpetual").value == "perpetual"
    for raw in ("[]/[]/[]", "4/30/[][]", "09/14/20[]"):
        assert V.expiration_gold(raw).skip == "unparsed"


def test_date_matching_partial():
    gold = {"year": 2016, "month": None, "day": None}
    assert V.date_answer_matches(gold, {"year": 2016, "month": 3, "day": 1})
    assert not V.date_answer_matches({"year": 2016, "month": 3, "day": 1}, {"year": 2016, "month": None,
                                                                             "day": None})
    assert not V.date_answer_matches("perpetual", {"year": 2016, "month": 3, "day": 1})


def test_suspect_century():
    assert V.reference_year("GpaqAcquisitionHoldingsInc_20200123_S-4A_EX-10.6_11951677_EX-10.6_License Agreement",
                            None, None) == 2020
    assert V.reference_year("GLOBALTECHNOLOGIESLTD_06_08_2020-EX-10.16-CONSULTING AGREEMENT", "1/2/20", None) == 2020
    assert V.reference_year("X_20151216_8-K", "11/17/15", None) == 2015
    assert V.suspect_century("12/31/34", {"year": 1934, "month": 12, "day": 31}, 2020)
    assert not V.suspect_century("12/31/2034", {"year": 2034, "month": 12, "day": 31}, 2020)
    assert not V.suspect_century("12/31/99", {"year": 1999, "month": 12, "day": 31}, 1997)


def test_law():
    assert V.law_gold("New York").value == "New York"
    assert V.law_gold("Ontario, Canada").value == "Ontario, Canada"
    assert V.law_gold("[* * *]").skip == "redacted or empty"
    assert V.law_gold("People's Republic of China; United Nations Convention on Contract for the International "
                      "Sale of Goods").skip == "not a place"
    assert V.law_gold("Delaware, Illinois").skip == "several places"
    assert V.laws_match("the State of New York, U.S.A.", "New York")
    assert V.laws_match("People's Republic of China", "China")
    assert not V.laws_match("New York", "Delaware")
    assert V.law_place_set("Delaware, Illinois") == {"delaware", "illinois"}
    assert V.law_place_set("[* * *]") is None
