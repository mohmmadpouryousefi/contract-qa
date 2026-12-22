"""Split the 200 contracts into two disjoint corpora of 100, dev and test.

Deterministic: the extractor's 20 dev contracts go to dev (its prompt was tuned on them); the other 180 are
visited in an order fixed by SEED and each is put where it keeps the corpora most balanced; then pairwise swaps
run until no swap improves the balance. Balance = sum over features of (dev count - test count)^2. Features:
the Yes answers of every Yes/No question category, which contracts can carry each value and "not found"
question, set-question memberships, whether the contract can be named, and its length. One seed, no search over
seeds.
"""

import random
from collections.abc import Callable

from contract_qa.cuad import YES_NO_CATEGORIES
from contract_qa.gold import VALUE_GOLD, Facts
from contract_qa.values import PERPETUAL

SEED = 42
SIZE = 100

FEATURES: dict[str, Callable[[Facts], bool]] = {
    **{f"yes:{cat}": (lambda f, cat=cat: f.yes[cat]) for cat in YES_NO_CATEGORIES},
    **{f"value_ok:{cat}": (lambda f, cat=cat: f.value_ok(cat)) for cat in VALUE_GOLD},
    **{f"value_absent:{cat}": (lambda f, cat=cat: f.value_absent(cat)) for cat in VALUE_GOLD},
    "has_answer:Renewal Term": lambda f: f.has_answer["Renewal Term"],
    "has_answer:Notice Period To Terminate Renewal": lambda f: f.has_answer["Notice Period To Terminate Renewal"],
    "perpetual": lambda f: f.value["Expiration Date"].value == PERPETUAL,
    "nameable": lambda f: f.ref is not None,
}


def feature_matrix(facts: list[Facts], n_tokens: dict[str, int]) -> dict[str, list[int]]:
    median = sorted(n_tokens[f.doc_id] for f in facts)[len(facts) // 2]
    rows = {f.doc_id: [int(fn(f)) for fn in FEATURES.values()] for f in facts}
    for f in facts:
        rows[f.doc_id].append(int(n_tokens[f.doc_id] >= median))  # "long"
    return rows


def imbalance(dev_sum: list[int], test_sum: list[int]) -> int:
    return sum((d - t) ** 2 for d, t in zip(dev_sum, test_sum, strict=True))


def make_split(facts: list[Facts], n_tokens: dict[str, int], forced_dev: set[str],
               seed: int = SEED) -> dict:
    if len(facts) != 2 * SIZE:
        raise ValueError(f"expected {2 * SIZE} contracts, got {len(facts)}")
    rows = feature_matrix(facts, n_tokens)
    names = [*FEATURES, "long"]
    width = len(names)
    dev, test = [], []
    dev_sum, test_sum = [0] * width, [0] * width

    def add(target: list, total: list, doc_id: str) -> None:
        target.append(doc_id)
        for i, v in enumerate(rows[doc_id]):
            total[i] += v

    for doc_id in sorted(forced_dev):
        add(dev, dev_sum, doc_id)
    rest = sorted(f.doc_id for f in facts if f.doc_id not in forced_dev)
    random.Random(seed).shuffle(rest)
    for doc_id in rest:
        options = []
        if len(dev) < SIZE:
            options.append((imbalance([a + b for a, b in zip(dev_sum, rows[doc_id])], test_sum), 0))
        if len(test) < SIZE:
            options.append((imbalance(dev_sum, [a + b for a, b in zip(test_sum, rows[doc_id])]), 1))
        _, side = min(options)
        add(*((dev, dev_sum) if side == 0 else (test, test_sum)), doc_id)

    # swaps: a non-forced dev contract for a test contract, while that lowers the imbalance
    improved = True
    while improved:
        improved = False
        current = imbalance(dev_sum, test_sum)
        for i, d in enumerate(dev):
            if d in forced_dev:
                continue
            for j, t in enumerate(test):
                delta = [b - a for a, b in zip(rows[d], rows[t])]
                new_dev = [x + y for x, y in zip(dev_sum, delta)]
                new_test = [x - y for x, y in zip(test_sum, delta)]
                if imbalance(new_dev, new_test) < current:
                    dev[i], test[j] = t, d
                    dev_sum, test_sum = new_dev, new_test
                    current = imbalance(dev_sum, test_sum)
                    d = t
                    improved = True

    return {
        "seed": seed,
        "method": "extractor dev forced into dev; greedy by seeded order; pairwise swaps (see split.py)",
        "dev": sorted(dev),
        "test": sorted(test),
        "balance": {name: [dev_sum[i], test_sum[i]] for i, name in enumerate(names)},
        "imbalance": imbalance(dev_sum, test_sum),
    }
