# contract-qa

[![CI](https://github.com/mohmmadpouryousefi/contract-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/mohmmadpouryousefi/contract-qa/actions/workflows/ci.yml)

An agent that answers questions about a collection of contracts and cites the exact clause for each answer:

- *Which contracts require a party's consent before they can be assigned?*
- *Which law governs the agency agreement between X and Y?*
- *How many contracts restrict a party from competing?*

It builds on [contract_extractor](https://github.com/mohmmadpouryousefi/contract_extractor) and is evaluated against the
expert labels of [CUAD](https://www.atticusprojectai.org/cuad), a public set of annotated commercial contracts.

> **Status: work in progress.** All results below are on the **dev** half of the data, which is used for tuning. The
> held-out test half has not been touched. It will be scored once, at the end.

## How it works

The contracts are split into passages and stored in Postgres, next to six fields extracted from each contract earlier
(parties, dates, governing law, termination for convenience). A Gemini model answers a question with these tools:

| Tool | What it does |
|---|---|
| `query_contracts` | read-only SQL over the extracted fields |
| `search_clauses`, `get_clause` | keyword search over the contract text, and the full text of a passage |
| `check_contracts` | for "which" and "how many" questions: code goes through **every** contract, finds its 8 best passages (BM25), and a model judges whether they meet the condition, with a quote |
| `final_answer_from_checks` | code combines the checks into the answer: intersecting, counting and citing are not left to the model |

Every quote is compared with the contract text. A quote that isn't there counts as fabricated.

## How it is evaluated

- **The answer key comes from CUAD's labels, by script.** No answer is written or edited by hand, and no language model
  grades an answer.
- **200 contracts, split in half:** 100 for development and 100 for the final test. There are 73 dev questions of four
  types: lists across contracts (A), facts about one contract (B), combinations and counts (C), and questions whose answer
  is "not in the contract" (D).
- **Results are reported per question type,** never as one pooled number.
- **Two baselines on the same questions:**
  - *Long context:* a model reads every contract in full, once, and answers all A and C questions from that pass.
  - *Fields only:* SQL over the extracted fields, with no model.

The full design is in [notes/plan.md](notes/plan.md).

## Dev results so far

**These are development numbers, not final results.** The agent has only run on a fixed set of 10 questions, once per
version, so differences of a few points mean little.

Agent v5 against the long-context baseline, on the 5 cross-contract questions of that set:

| Dev question | Agent v5 | Long context |
|---|---|---|
| A01 Consent to assignment | F1 0.97 | F1 0.97 |
| A08 Exclusivity | F1 0.60 | F1 0.76 |
| A14 Non-compete | F1 0.69 | F1 0.78 |
| C03 New York law and change of control | F1 0.62 | F1 0.83 |
| C08 Count: IP ownership assignment (25) | 12 too many | 1 too few |

- **The agent is behind the baseline on 4 of these 5 questions and level on one.** On the other 5 (single contracts and
  "not found"), which the baseline doesn't attempt, it got 4 right.
- **Agent v6**, the current version, allows only one check per condition, because v5 lost points by combining overlapping
  checks. It has not been run yet.

The baselines on all 73 dev questions, one run each ("–": not attempted):

| Dev, by question type | Long context | Fields only |
|---|---|---|
| A: lists | mean F1 0.78 (15 of 15 questions) | F1 0.87 (1 of 15) |
| B: facts about one contract | – | 14 of 17 correct (17 of 40) |
| C: lists | mean F1 0.75 (7 of 7) | – |
| C: counts | 0 of 3 exact | – |
| D: not in the contract | – | 4 of 4 correct (4 of 8) |

**Cost:** a v5 agent question cost $0.005–0.10. One pass of the long-context baseline costs about $0.59 and answers all 25
A and C questions, so it is cheaper for a batch and more expensive for a single new question.

**What didn't work:** a stricter prompt for the judge (quote first, then a reason, then the decision) failed a rule set
before its test: it lost correct answers and let in more wrong ones. That and other dead ends are in
[notes/agent.md](notes/agent.md).

## Running it

You need [uv](https://docs.astral.sh/uv/), Docker, and a Gemini API key for questions. Tests need no key.

```bash
uv sync
uv run scripts/download_data.py    # CUAD texts and the extractor's outputs (free, public)
docker compose up -d               # Postgres with pgvector on localhost:5433
uv run scripts/build_db.py         # build the dev database (no API calls)
uv run pytest
```

Put `GEMINI_API_KEY=...` in a file named `.env`, then ask about the dev contracts. **This uses your
Gemini quota and can cost money:** a question across all contracts took about 10–45 requests, a question about one
contract about 4–15.

```bash
uv run contract-qa "Which law governs the agency agreement between MICOA and Stratton, Cheeseman & Walsh?"
```

Every request is counted in a local log. `uv run scripts/quota.py` shows today's calls, how many are left of the free
tier's 500 per day, and the next reset. On the day the counting starts, the number left is unknown. For another limit, set
`GEMINI_DAILY_LIMITS=gemini-3.5-flash-lite=1000` in `.env`.

The runs and their scores:

```bash
uv run scripts/run_fields_only.py                                   # free
uv run scripts/score_run.py data/runs/fields_only__v1/dev_run1.jsonl
uv run scripts/run_agent.py --smoke --check-batch 5                 # shows the maximum calls and cost; --yes starts it
```

## Known limits

- **Labels aren't perfect.** Some CUAD labels are debatable, and close categories overlap: the same clause can be labelled
  Exclusivity in one contract and Non-Compete in another. This limits every system's score.
- **Search can miss a clause.** The judge sees 8 passages per contract, not the whole contract.
- **The extracted fields contain errors,** and look better on dev than they will on test, because the extractor was tuned on
  20 of the dev contracts.
- **The baselines get help the agent doesn't:** they read the question's category directly instead of its text.
- 100 contracts per half is small. The results say little about collections of thousands.
- This is a research project, not legal advice.

## Data and license

The contracts and labels are from CUAD v1 by The Atticus Project, licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They are downloaded, not stored in this repository, but the
saved runs in `data/runs/` quote passages from them.

The code is released under the [MIT License](LICENSE). It does not cover the CUAD text quoted in `data/runs/`.
