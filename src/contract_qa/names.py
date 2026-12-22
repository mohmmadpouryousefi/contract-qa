"""Clean CUAD party names so questions can name a contract as "the {document type} between {A} and {B}".

Rule (plan, "Corpus and split"): keep names with a distinctive word after norm_name; drop placeholders, role
words and "X and Y" combinations of other listed parties; deduplicate; take the first two. Typos stay as labelled.
"""

import re

from contract_extractor.evaluate import norm_name
from contract_extractor.gold import parse_parties

# Words that alone don't identify a party: roles, generic nouns and the connecting words of boilerplate such as
# "Each Party or any of its Affiliates providing services hereunder" or "the individual or legal entity
# identified on the cover page".
GENERIC_WORDS = {
    "a", "an", "and", "any", "as", "by", "each", "for", "foregoing", "herein", "hereunder", "identified", "in",
    "is", "its", "of", "on", "or", "referred", "the", "to", "together", "individually", "collectively",
    "party", "parties", "affiliate", "affiliates", "subsidiary", "subsidiaries", "other", "all", "shall", "be",
    "providing", "receiving", "services", "individual", "legal", "entity", "cover", "page", "you",
    "customer", "supplier", "seller", "buyer", "vendor", "client", "consultant", "contractor", "distributor",
    "franchisee", "franchisor", "licensor", "licensee", "manufacturer", "publisher", "publishers", "investor",
    "web", "site", "owners", "owner", "software",
}


def is_distinctive(name: str) -> bool:
    return any(w not in GENERIC_WORDS for w in norm_name(name).split())


def is_combination(name: str, others: list[str]) -> bool:
    """'Stryker and Conformis' where both sides are (the names or aliases of) other listed parties.
    'The Babcock and Wilcox Company' is not: neither side equals another party."""
    others_norm = {norm_name(o) for o in others} - {""}
    sides = re.split(r"\band\b|&", name, flags=re.IGNORECASE)
    return len(sides) >= 2 and all(norm_name(s) in others_norm for s in sides)


def unwrap(raw: str) -> str:
    """'(A ("a"); B ("b"))' -> 'A ("a"); B ("b")'. Three CUAD labels are wrapped whole in parentheses (one
    without the closing one), which parse_parties reads as a single empty name."""
    raw = raw.strip()
    if not raw.startswith("("):
        return raw
    raw = raw[1:]
    if raw.count(")") > raw.count("(") and raw.endswith(")"):
        raw = raw[:-1]
    return raw


def clean_parties(raw: str | None) -> list[str]:
    """Up to two usable party names, in label order."""
    if not raw:
        return []
    parties = parse_parties(unwrap(raw))
    known = [p["name"] for p in parties] + [p["alias"] for p in parties if p.get("alias")]
    names, seen = [], set()
    for p in parties:
        name = " ".join(p["name"].split())
        n = norm_name(name)
        if not n or n in seen or not is_distinctive(name):
            continue
        if is_combination(name, [k for k in known if k != p["name"]]):
            continue
        seen.add(n)
        names.append(name)
    return names[:2]


def contract_ref(doc_type: str, names: list[str]) -> str | None:
    """How questions refer to a contract; None if it has no usable party name."""
    if len(names) >= 2:
        return f"the {doc_type} between {names[0]} and {names[1]}"
    if len(names) == 1:
        return f"the {doc_type} of {names[0]}"
    return None
