"""Per-contract gold facts derived from CUAD labels by rule. Questions and the split read these, nothing else."""

from dataclasses import dataclass, field

from contract_qa import values as V
from contract_qa.cuad import YES_NO_CATEGORIES, Contract
from contract_qa.names import clean_parties, contract_ref

VALUE_GOLD = {
    "Renewal Term": V.renewal_gold,
    "Notice Period To Terminate Renewal": V.notice_gold,
    "Expiration Date": V.expiration_gold,
    "Governing Law": V.law_gold,
}


@dataclass
class Facts:
    doc_id: str
    ref: str | None                              # how questions name the contract; None if no usable name
    yes: dict[str, bool] = field(default_factory=dict)        # Yes/No category -> answered Yes
    has_clause: dict[str, bool] = field(default_factory=dict)  # every used category -> CUAD gives a clause
    has_answer: dict[str, bool] = field(default_factory=dict)  # value category -> CUAD gives an answer
    value: dict[str, V.Gold] = field(default_factory=dict)     # value category -> scorable gold or skip
    law_places: set[str] | None = None           # for "governed by X law" filters; None = unusable label
    notes: list[str] = field(default_factory=list)  # suspected label issues, logged not fixed

    def value_ok(self, cat: str) -> bool:
        """Usable for a single-contract value question: scorable answer and a clause to cite."""
        return self.value[cat].skip is None and self.has_clause[cat]

    def value_absent(self, cat: str) -> bool:
        """Usable for a "not in the contract" question: CUAD gives neither clause nor answer."""
        return not self.has_clause[cat] and not self.has_answer[cat]

    def value_unknown(self, cat: str) -> bool:
        """A clause without an answer (e.g. "3 years from the Effective Date", no computed date): neither in nor
        out of a set built on this category, so set questions ignore the contract."""
        return self.has_clause[cat] and not self.has_answer[cat]


def facts_for(c: Contract) -> Facts:
    f = Facts(doc_id=c.doc_id, ref=contract_ref(c.doc_type, clean_parties(c.parties_raw)))
    for cat in YES_NO_CATEGORIES:
        label = c.labels[cat]
        if label.answer not in ("Yes", "No") or (label.answer == "Yes") != bool(label.snippets):
            raise ValueError(f"{c.doc_id}: inconsistent {cat} label {label.answer!r}")
        f.yes[cat] = label.answer == "Yes"
        f.has_clause[cat] = bool(label.snippets)
    for cat, derive in VALUE_GOLD.items():
        label = c.labels[cat]
        f.has_clause[cat] = bool(label.snippets)
        f.has_answer[cat] = label.answer is not None and label.answer.strip() not in ("", "[]")
        f.value[cat] = derive(label.answer)
    exp = f.value["Expiration Date"]
    if exp.skip is None and exp.value != V.PERPETUAL:
        ref_year = V.reference_year(c.doc_id, c.agreement_date_raw, c.effective_date_raw)
        if V.suspect_century(c.labels["Expiration Date"].answer, exp.value, ref_year):
            f.notes.append(f"Expiration Date {c.labels['Expiration Date'].answer!r}: two-digit year converts to "
                           f"{exp.value['year']}, before the contract's year {ref_year}")
            f.value["Expiration Date"] = V.skipped("suspect century")
    f.law_places = V.law_place_set(c.labels["Governing Law"].answer)
    return f
