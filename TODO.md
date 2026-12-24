# contract-qa: to do

From the review on 2026-12-24 (repo at commit `4359681`). The steps are in build order: the free ones that the paid ones depend on come first.

**Goal of this round:** find out whether the agent beats the simple per-contract baseline on cross-contract questions.

**Rules that apply to every step**
- Dev corpus only.
- Ask before any API run, and state the number of calls and the cost first.
- A change to the prompt or to tool behaviour gets a new agent version.
- Committed run files are never edited.

Costs marked "est." are estimates, not measurements.

---

## 1. Record what already happened (no API calls)

- [x] `notes/agent.md`: add the v2 result of dev smoke run 0, including the drop:

  | | v1 | v2 |
  |---|---|---|
  | A01: contracts found (of 73) | 14 | 2 |
  | A01: recall / F1 | 0.19 / 0.32 | 0.03 / 0.05 |
  | A01: cost | $0.023 | $0.057 |
  | B09, B17 | both correct | both correct |
  | Whole run | 16 calls, $0.033 | 17 calls, $0.064 |

- [x] Add the diagnosis: on 50 sampled dev contracts, the agent's first search already showed the right clause for 23 of the 38 correct ones. The model then opened two contracts and answered with those two. One run per version, so part of the drop may be noise.
- [x] `notes/agent.md`: fix the outdated lines ("nothing has been run on a question yet", "There is no measured cost yet", the smoke run under "Still open").
- [x] `CLAUDE.md`: fix the status ("not yet run on any question").

**Done when:** the notes match the two committed run files.

## 2. Measure search without the model (no API calls)

- [x] Add `scripts/eval_search.py`. For each category and each correct dev contract, check whether the labelled clause is in the top 1, 3 and 5 chunks.
- [x] Commit the list of test queries, so every search change is compared on the same ones.
- [x] Keep the labels inside this script. The agent, the tools and the database must never import or see them.
- [x] Write down the starting point on all 100 dev contracts. My numbers on 50 contracts, with queries I wrote by hand:

  | | top 1 | top 3 | top 5 |
  |---|---|---|---|
  | All 15 A categories | 61% | 77% | 84% |

- [x] Note the weak categories. Non-Compete was worst: 2 of 10 in the top 5.

`ts_rank_cd` instead of `ts_rank` made no real difference, so don't spend time there.

**Done when:** one command prints the table for all 100 dev contracts.

## 3. Fix the smoke set (no API calls)

- [x] Use the same 10 questions for every version. Suggested set:

  | Type | Questions | What they test |
  |---|---|---|
  | A | A01, A08, A14 | large set, medium set, weakest search |
  | C | C03, C08 | combined conditions, count |
  | B | B04, B09, B17 | a "no" answer, governing law, renewal term |
  | D | D03, D07 | "not found" |

- [x] Add `scripts/score_run.py` (or similar) that prints the scores of a run file per question type, plus cost and calls. There is no script for this yet.

**Done when:** the committed v1 and v2 run files can be scored with one command.

## 4. Build the per-contract baseline (needs your OK to run)

- [ ] Follow `notes/plan.md`: one call per contract, full text, all categories at once, results cached.
- [ ] Give a quote for every "yes", and check it with the same quote check the agent uses.
- [ ] Write the results in the same record format, so the same scorer reads them.
- [ ] Test on 2 or 3 contracts first, then run all 100.
- [ ] **Cost:** about 100 calls and $0.50 for all 25 A and C questions (from the plan).

**Done when:** all dev A and C questions have baseline scores.

## 5. Build agent v3: `check_contracts` (needs your OK to run)

**The idea:** the model chooses the question and the search words. Code goes through the contracts, so none is forgotten.

- [ ] Add the tool `check_contracts(criterion, query, doc_ids?)`:
  - [ ] For each contract, take the top 5 chunks for `query`.
  - [ ] Make one small model call: does this contract meet the criterion? Return yes/no and a quote.
  - [ ] Check each quote in code. Mark failures instead of dropping them silently.
  - [ ] Report contracts with no matching chunk separately, not as a plain "no".
- [ ] Let `final_answer` refer to a result by ID, and let code fill in the doc_ids and citations. Otherwise the model has to copy up to 73 contracts and quotes by hand. The stored answer must still validate as `FinalAnswer`; the scorer stays unchanged.
- [ ] Combined questions: one check per condition, then intersect in code. Counts: count in code.
- [ ] Cache verdicts by criterion, query, contract and version, so a resumed run doesn't pay twice.
- [ ] Count the calls inside the tool in `usage` and in the worst-case cost.
- [ ] Save every verdict in the record. The current trace keeps only 300 characters per result, too little to see why a contract was missed.
- [ ] Keep contract text marked as data, not instructions, in the new prompt too.
- [ ] Add tests with a scripted model: a failed quote, a contract without chunks, a resumed run, an intersection.
- [ ] Set `AGENT_VERSION = "v3"`.

**Decide first: calls per question.** One contract per call means about 100 calls per cross-contract question (est. $0.05). At 6 s between calls that is about 10 minutes, and it can hit the free-tier limit. Batches of 5 contracts need about 20 calls, but the model may mix contracts up. Try both on A01.

**Done when:** v3 answers A01 with every contract checked, and the record shows each verdict.

## 6. Compare on dev (needs your OK to run)

- [ ] Run v2 and v3 on the 10 smoke questions. Est. for v3 with one contract per call: up to about 550 calls, $0.30.
- [ ] Compare v2, v3 and the baseline per question type. Never pool the types.
- [ ] If v3 looks better, run all dev questions 3 times and use the paired bootstrap. State calls and cost first.
- [ ] Split the A errors into two groups: the clause never reached the model (search), or it did and the verdict was wrong (reading).
- [ ] Decide what "cost" means in the decision criterion and write it in `notes/plan.md`:
  - **Whole batch:** the baseline costs about $0.02 per A/C question, so "less than a quarter of its cost" looks out of reach for the agent.
  - **One new question:** the baseline needs a new pass over the corpus (about $0.50), and the agent needs about $0.05.

**Done when:** you can say in one sentence where the agent wins and where it doesn't.

## 7. Improve search, only if step 6 shows it is the problem

- [ ] Try better queries first: synonyms, phrases, 2 or 3 queries per criterion. Measure with step 2, for free.
- [ ] Then add vector search for about 8,800 dev chunks. State the cost and get an OK before embedding.
- [ ] Compare keyword, vector and both combined with `eval_search.py` before running the agent.
- [ ] Keep it only if the top-5 numbers improve, and give it a new agent version.

## 8. Clean up the repo (no API calls)

- [ ] `README.md` is empty. Write: what it does, how it is evaluated, dev results (labelled as dev), how to run it, known limits.
- [ ] `pyproject.toml`: replace "Add your description here".
- [ ] The `contract-qa` command prints "Hello from contract-qa!". Connect it to `ask.py` or remove it.
- [ ] Add GitHub Actions: ruff and pytest, with a pgvector service for the database tests. The CUAD texts are not in the repo, so download them in CI or accept that those tests skip.
- [ ] Run the full tests locally with the database up. In my copy 73 passed and 22 were skipped.
- [ ] Add a license.
- [ ] Check that `main` is pushed.

This step doesn't depend on the others, so it fits in any gap.

## 9. Before the test corpus

- [ ] Build the "fields only" baseline from `notes/plan.md`.
- [ ] Choose the margin M from the dev confidence intervals.
- [ ] Commit the decision criteria, prompts, tools and scorer.
- [ ] Only then: build the test database and questions, run each system 3 times, score once.
- [ ] Run the prompt-injection test from the plan.
- [ ] Put the final results in the README, including what didn't work.
