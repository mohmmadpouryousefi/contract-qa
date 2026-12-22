"""Load CUAD's labels and texts for the 200 contracts that have plain text.

Everything that reads CUAD goes through this module, so gold spans and citation locating see the same text.
Downloaded files are untrusted data: clause lists are parsed with ast.literal_eval, never eval.
"""

import ast
import json
import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import pandas as pd
from contract_extractor.verify import normalize

RAW_DIR = Path("data/raw/cuad/CUAD_v1")
EXTRACTOR_DIR = Path("data/raw/extractor")
EXTRACTOR_GOLD = EXTRACTOR_DIR / "processed/gold.jsonl"
EXTRACTOR_RUN = EXTRACTOR_DIR / "runs/gemini-3.5-flash-lite__v2"  # v2 run 1

OMITTED = "<omitted>"

# The Yes/No categories with enough Yes and No answers for cross-contract questions (plan, step 1).
# CSV column names; the clause column is the name itself, the answer column is f"{name}-Answer".
YES_NO_CATEGORIES = [
    "Anti-Assignment",
    "Cap On Liability",
    "License Grant",
    "Audit Rights",
    "Termination For Convenience",
    "Post-Termination Services",
    "Insurance",
    "Exclusivity",
    "Minimum Commitment",
    "Revenue/Profit Sharing",
    "Non-Transferable License",
    "Ip Ownership Assignment",
    "Change Of Control",
    "Non-Compete",
    "Uncapped Liability",
]

# Value categories used in questions. The notice column's answer header has a space before "Answer" in the CSV.
VALUE_CATEGORIES = {
    "Expiration Date": "Expiration Date-Answer",
    "Renewal Term": "Renewal Term-Answer",
    "Notice Period To Terminate Renewal": "Notice Period To Terminate Renewal- Answer",
    "Governing Law": "Governing Law-Answer",
}

# README category name -> CSV column, for the five that differ (plan, "Official CUAD category descriptions")
README_TO_CSV = {
    "Notice to Terminate Renewal": "Notice Period To Terminate Renewal",
    "Right of First Refusal, Offer or Negotiation (ROFR/ROFO/ROFN)": "Rofr/Rofo/Rofn",
    "Price Restriction": "Price Restrictions",
    "Affiliate IP License-Licensor": "Affiliate License-Licensor",
    "Affiliate IP License-Licensee": "Affiliate License-Licensee",
}


@dataclass
class Label:
    snippets: list[str]   # clause texts as CUAD gives them (may contain "<omitted>")
    answer: str | None    # "Yes"/"No" for Yes/No categories; free text or None for value categories


@dataclass
class Contract:
    doc_id: str           # Path(Filename).stem, as in the extractor
    txt_path: Path
    doc_type: str         # CUAD "Document Name-Answer", whitespace collapsed
    parties_raw: str | None
    agreement_date_raw: str | None
    effective_date_raw: str | None
    labels: dict[str, Label] = field(default_factory=dict)


def key(name: str) -> str:
    """The extractor's join key between CSV file names and text file names."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def parse_snippets(cell) -> list[str]:
    if not isinstance(cell, str) or not cell.strip():
        return []
    value = ast.literal_eval(cell)
    if not isinstance(value, list) or not all(isinstance(s, str) for s in value):
        raise ValueError(f"unexpected clause cell: {cell[:80]!r}")
    return value


def clean_answer(cell) -> str | None:
    if not isinstance(cell, str):
        return None
    cell = cell.strip()
    return cell or None


def load_contracts(raw_dir: Path = RAW_DIR) -> list[Contract]:
    """The contracts with local text, in CSV order, with the labels of every category the questions use."""
    df = pd.read_csv(raw_dir / "master_clauses.csv")
    txt_by_key = {key(p.stem): p for p in sorted((raw_dir / "full_contract_txt").rglob("*.txt"))}
    contracts = []
    for _, row in df.iterrows():
        path = txt_by_key.get(key(Path(row["Filename"]).stem))
        if path is None:
            continue
        c = Contract(
            doc_id=Path(row["Filename"]).stem,
            txt_path=path,
            doc_type=" ".join(str(row["Document Name-Answer"]).split()),
            parties_raw=clean_answer(row["Parties-Answer"]),
            agreement_date_raw=clean_answer(row["Agreement Date-Answer"]),
            effective_date_raw=clean_answer(row["Effective Date-Answer"]),
        )
        for cat in YES_NO_CATEGORIES:
            c.labels[cat] = Label(parse_snippets(row[cat]), clean_answer(row[f"{cat}-Answer"]))
        for cat, answer_col in VALUE_CATEGORIES.items():
            c.labels[cat] = Label(parse_snippets(row[cat]), clean_answer(row[answer_col]))
        contracts.append(c)
    return contracts


def read_text(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8")


@cache
def normalized_text(path: Path) -> str:
    """The contract text in the extractor's normalized space (verify.normalize). All offsets live here."""
    return normalize(read_text(path))


def snippet_parts(snippets: list[str]) -> list[str]:
    """Split multi-part snippets on "<omitted>"; drop empty parts."""
    return [p.strip() for s in snippets for p in s.split(OMITTED) if p.strip()]


def find_all(haystack: str, needle: str) -> list[tuple[int, int]]:
    spans, start = [], haystack.find(needle)
    while start != -1:
        spans.append((start, start + len(needle)))
        start = haystack.find(needle, start + 1)
    return spans


def gold_spans(contract: Contract, categories: list[str], whole_only: bool = False) -> list[tuple[int, int]]:
    """Character spans, in normalized text, of every occurrence of every clause part of these categories.
    whole_only: only snippets that are a single part (no "<omitted>"), i.e. whole clauses, not fragments.
    Raises if a part can't be found: the plan's step-1 check found all 5,431 parts, so a miss is a bug."""
    text = normalized_text(contract.txt_path)
    spans = []
    for cat in categories:
        for snippet in contract.labels[cat].snippets:
            parts = snippet_parts([snippet])
            if whole_only and len(parts) != 1:
                continue
            for part in parts:
                found = find_all(text, normalize(part))
                if not found:
                    raise ValueError(f"{contract.doc_id}: {cat} part not found: {part[:80]!r}")
                spans += found
    return sorted(set(spans))


def load_extractor_split(path: Path = EXTRACTOR_GOLD) -> dict[str, str]:
    """doc_id -> the extractor's split ("dev", "test", "unused")."""
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["doc_id"]: r["split"] for r in records}


def read_category_descriptions(raw_dir: Path = RAW_DIR) -> str:
    return (raw_dir / "CUAD v1 ReadMe _ Datasheet" / "CUAD_v1_README.txt").read_text(encoding="utf-8")
