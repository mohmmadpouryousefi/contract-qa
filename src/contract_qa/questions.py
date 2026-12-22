"""Question templates and the generator. Every gold answer is derived from CUAD labels by rule.

One wording per category, written from CUAD's official category descriptions (quoted in notes/plan.md) and used
by every question type: A asks "Which contracts {predicate}?", B asks "Does {contract} {predicate}?", C combines
predicates. Wording is not the category name verbatim, so keyword match alone doesn't solve it.
"""

import json
import random
from collections import Counter
from dataclasses import asdict, dataclass, field

from contract_extractor.evaluate import law_places

from contract_qa.cuad import YES_NO_CATEGORIES
from contract_qa.gold import Facts
from contract_qa.values import PERPETUAL, Duration, canonical_duration

VERSION = "v1"
SEED = 42

# Base-form predicates, one per Yes/No category (plan: "one wording per category").
PREDICATES = {
    "Anti-Assignment":
        "require a party's consent or notice for the contract to be assigned to a third party",
    "Cap On Liability":
        "put a cap or time limit on a party's liability for breach of its obligations, such as a maximum amount "
        "of recovery or a time limit for the other party to bring claims",
    "License Grant":
        "contain a license granted by one party to the other party",
    "Audit Rights":
        "give a party the right to audit the other party's books, records or physical locations to ensure "
        "compliance with the contract",
    "Termination For Convenience":
        "let a party terminate the contract without cause, solely by giving notice and letting a waiting period "
        "expire",
    "Post-Termination Services":
        "subject a party to obligations after the contract terminates or expires, such as transition services, "
        "payments, transfer of IP, wind-down or last-buy commitments",
    "Insurance":
        "require one party to maintain insurance for the benefit of the other party",
    "Exclusivity":
        "contain an exclusive dealing commitment with the other party, such as a commitment to buy all "
        "requirements of certain technology, goods or services from one party, or a prohibition on licensing or "
        "selling technology, goods or services to third parties or on collaborating or working with other "
        "parties, during the contract or after it ends",
    "Minimum Commitment":
        "require a party to buy a minimum order size, or a minimum amount or number of units per time period, "
        "from the other party",
    "Revenue/Profit Sharing":
        "require one party to share revenue or profit with the other party for any technology, goods or services",
    "Non-Transferable License":
        "limit a party's ability to transfer a license granted under the contract to a third party",
    "Ip Ownership Assignment":
        "make intellectual property created by one party the property of the other party, either under the "
        "contract's terms or upon certain events",
    "Change Of Control":
        "give a party the right to terminate, or require consent or notice, if a party undergoes a change of "
        "control, such as a merger, stock sale, transfer of all or substantially all of its assets or business, "
        "or assignment by operation of law",
    "Non-Compete":
        "restrict a party from competing with the other party or from operating in a certain geography, business "
        "or technology sector",
    "Uncapped Liability":
        "leave a party's liability for breach of its obligations uncapped, including uncapped liability for one "
        "type of breach such as IP infringement or breach of confidentiality",
}

# Single-contract value templates (B, and D when CUAD gives no clause). {contract} is the contract reference.
VALUE_TEMPLATES = {
    "Governing Law": ("governing_law",
                      "Which state's or country's law governs the interpretation of {contract}?"),
    "Renewal Term": ("duration",
                     ("After the initial term of {contract} expires, what is the renewal term (including automatic "
                      "extensions and extensions by one party giving prior notice)?")),
    "Notice Period To Terminate Renewal": ("duration",
                                           "What notice period is required to terminate the renewal of {contract}?"),
    "Expiration Date": ("date", "On what date does the initial term of {contract} expire?"),
}

# Set questions over value categories (C)
RENEWAL_SET = ("Which contracts have a renewal term after the initial term expires (including automatic extensions "
               "and extensions by one party giving prior notice)?")
NOTICE_SET = "Which contracts require a notice period to terminate renewal?"

# Fixed pairs of categories that can share a clause (plan: Groups 3 and 5)
CATEGORY_PAIRS = [("Cap On Liability", "Uncapped Liability"), ("Anti-Assignment", "Change Of Control")]

MIN_A_YES = 20       # A questions: categories with at least this many Yes in the corpus
MIN_SET_SIZE = 3     # C set questions: at least this many contracts in the answer
N_B_PER_GROUP = 8    # B: 8 yes/no + 8 per value field
MAX_SAME_VALUE = N_B_PER_GROUP // 2  # B values: questions per field that may share one gold value
N_D_PER_FIELD = 2    # D: 2 per value field
N_C_LAW = 3          # C: "governed by {law} law and {category}", for the 3 most common laws
N_C_COUNT = 3


@dataclass
class Question:
    qid: str
    version: str
    corpus: str
    type: str                  # A, B, C, D
    subtype: str               # e.g. "B-yes_no", "B-Governing Law", "C-count"
    text: str
    answer_kind: str           # contracts | yes_no | governing_law | date | duration | count
    categories: list[str]      # CUAD categories whose clauses count as correct citations
    gold: dict                 # {"doc_ids", "ignore"} | {"value", "alternatives"} | {"value"} | {"not_found"}
    doc_id: str | None = None  # the asked contract, for single-contract questions
    meta: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return asdict(self)


def gold_value(value) -> object:
    """JSON form of a gold value."""
    if isinstance(value, Duration):
        return value.model_dump()
    return value


def value_key(value) -> str:
    """Gold values that the scorer treats as the same answer get the same key."""
    if isinstance(value, Duration):
        return canonical_duration(value)
    if isinstance(value, str) and value != PERPETUAL:
        return " ".join(sorted(law_places(value)))
    return json.dumps(value, sort_keys=True)


class Infeasible(ValueError):
    """The corpus can't support a template as specified. Raised, never silently worked around, so the question
    set can't change shape between dev and test."""


def need(condition: bool, message: str) -> None:
    if not condition:
        raise Infeasible(message)


def law_display(place: str) -> str:
    return " ".join(w.capitalize() for w in place.split())


def generate(corpus: str, facts: list[Facts], seed: int = SEED) -> list[Question]:
    """All questions for one corpus. Deterministic in (corpus contracts, seed)."""
    rng = random.Random(f"{seed}:{corpus}")
    facts = sorted(facts, key=lambda f: f.doc_id)
    by_id = {f.doc_id: f for f in facts}
    named = [f for f in facts if f.ref is not None]
    questions: list[Question] = []

    def add(type_: str, subtype: str, text: str, kind: str, categories: list[str], gold: dict,
            doc_id: str | None = None, **meta) -> None:
        n = sum(q.type == type_ for q in questions) + 1
        questions.append(Question(f"{corpus}-{type_}{n:02d}", VERSION, corpus, type_, subtype, text, kind,
                                  categories, gold, doc_id, meta))

    def set_gold(members: list[str], ignore: list[str] = ()) -> dict:
        return {"doc_ids": sorted(members), "ignore": sorted(ignore)}

    # ---- A: one per Yes/No category with enough Yes in this corpus
    yes_count = {cat: sum(f.yes[cat] for f in facts) for cat in YES_NO_CATEGORIES}
    a_cats = [cat for cat in YES_NO_CATEGORIES if yes_count[cat] >= MIN_A_YES]
    need(len(a_cats) >= N_B_PER_GROUP, "too few A categories")
    for cat in a_cats:
        add("A", "A", f"Which contracts {PREDICATES[cat]}?", "contracts", [cat],
            set_gold([f.doc_id for f in facts if f.yes[cat]]), category=cat)

    # ---- B yes/no: 8 distinct categories, 4 Yes and 4 No, named contracts only
    cats = rng.sample(a_cats, N_B_PER_GROUP)
    answers = [True] * (N_B_PER_GROUP // 2) + [False] * (N_B_PER_GROUP - N_B_PER_GROUP // 2)
    rng.shuffle(answers)
    for cat, want in zip(cats, answers):
        pool = [f for f in named if f.yes[cat] == want]
        need(bool(pool), f"B yes/no: no named contract with {cat} = {want}")
        f = rng.choice(pool)
        add("B", "B-yes_no", f"Does {f.ref} {PREDICATES[cat]}?", "yes_no", [cat], {"value": want},
            doc_id=f.doc_id, category=cat)

    # ---- B values: 8 contracts per field with a scorable answer and a clause; at most half share one gold value,
    # so a constant answer ("successive 1 year" is 20 of 30 dev renewals) can't score more than 50%
    for cat, (kind, template) in VALUE_TEMPLATES.items():
        pool = [f for f in named if f.value_ok(cat)]
        rng.shuffle(pool)
        chosen, per_value = [], Counter()
        for f in pool:
            v = value_key(f.value[cat].value)
            if len(chosen) < N_B_PER_GROUP and per_value[v] < MAX_SAME_VALUE:
                chosen.append(f)
                per_value[v] += 1
        need(len(chosen) == N_B_PER_GROUP, f"B {cat}: only {len(chosen)} eligible contracts")
        for f in chosen:
            gold = f.value[cat]
            add("B", f"B-{cat}", template.format(contract=f.ref), kind, [cat],
                {"value": gold_value(gold.value), "alternatives": [gold_value(v) for v in gold.alternatives]},
                doc_id=f.doc_id, category=cat)

    # ---- C: set and count questions combining labels
    renewal_unknown = [f.doc_id for f in facts if f.value_unknown("Renewal Term")]
    add("C", "C-set", RENEWAL_SET, "contracts", ["Renewal Term"],
        set_gold([f.doc_id for f in facts if f.has_answer["Renewal Term"]], renewal_unknown))
    notice_cat = "Notice Period To Terminate Renewal"
    add("C", "C-set", NOTICE_SET, "contracts", [notice_cat],
        set_gold([f.doc_id for f in facts if f.has_answer[notice_cat]],
                 [f.doc_id for f in facts if f.value_unknown(notice_cat)]))

    # governed by one of the most common laws, and a Yes/No category
    place_counts = Counter(p for f in facts if f.law_places for p in f.law_places)
    top_places = sorted(place_counts, key=lambda p: (-place_counts[p], p))[:N_C_LAW]
    used = set()
    for place in top_places:
        law_ignore = [f.doc_id for f in facts if f.law_places is None and f.has_clause["Governing Law"]]
        options = [cat for cat in a_cats if cat not in used and sum(
            1 for f in facts if f.law_places and place in f.law_places and f.yes[cat]) >= MIN_SET_SIZE]
        need(bool(options), f"C: no category with {MIN_SET_SIZE}+ contracts under {place} law")
        cat = rng.choice(options)
        used.add(cat)
        members = [f.doc_id for f in facts if f.law_places and place in f.law_places and f.yes[cat]]
        add("C", "C-set", f"Which contracts governed by {law_display(place)} law {PREDICATES[cat]}?", "contracts",
            ["Governing Law", cat], set_gold(members, law_ignore), place=place, category=cat)

    for a, b in CATEGORY_PAIRS:
        members = [f.doc_id for f in facts if f.yes[a] and f.yes[b]]
        need(len(members) >= MIN_SET_SIZE, f"C: only {len(members)} contracts with both {a} and {b}")
        add("C", "C-set", f"Which contracts both {PREDICATES[a]}, and {PREDICATES[b]}?", "contracts", [a, b],
            set_gold(members), categories_pair=[a, b])

    left = [c for c in a_cats if c not in used]
    need(len(left) >= N_C_COUNT, "C: too few categories left for the count questions")
    for cat in rng.sample(left, N_C_COUNT):
        members = sorted(f.doc_id for f in facts if f.yes[cat])
        add("C", "C-count", f"How many contracts {PREDICATES[cat]}?", "count", [cat],
            {"value": len(members)}, category=cat, members=members)

    # ---- D: value templates on contracts where CUAD gives neither clause nor answer
    for cat, (kind, template) in VALUE_TEMPLATES.items():
        pool = [f for f in named if f.value_absent(cat)]
        need(len(pool) >= N_D_PER_FIELD, f"D {cat}: only {len(pool)} eligible contracts")
        for f in rng.sample(pool, N_D_PER_FIELD):
            add("D", f"D-{cat}", template.format(contract=f.ref), kind, [cat], {"not_found": True},
                doc_id=f.doc_id, category=cat)

    assert all(q.doc_id is None or q.doc_id in by_id for q in questions)
    return questions
