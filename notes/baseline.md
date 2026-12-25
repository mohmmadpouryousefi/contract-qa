# Per-contract long-context baseline (TODO step 4)

Decisions for `src/contract_qa/baseline.py` and `scripts/run_baseline.py` (2026-12-24, before any run). The design
is the plan's ("Systems compared", 1).

## What it does

- **One call per contract, full text, every item at once.** The items are the 15 Yes/No categories, a renewal term, a
  notice period to terminate renewal, and the governing law. Each answer is a yes/no (a value, for the law) plus one
  verbatim quote. The response is JSON with a fixed schema (`response_json_schema`), parsed with pydantic. An invalid
  response is recorded as `status: "error"` with no verdicts. The contract is then treated as meeting no condition:
  it is not retried and not dropped from the pass.
- **Same wording as the questions.** Each item is "Does this contract {predicate}?", where the predicate is the
  committed one from `questions.py` (`PREDICATES`, `RENEWAL_SET`, `NOTICE_SET`, the governing-law template). So the
  baseline is asked what the questions ask, in CUAD's definitions. It uses no labels.
- **The question goes in twice.** Each item's question appears in the versioned system prompt and as its schema
  field's description. `gemini.gemini_schema` replaces a `$ref` with its definition and drops the keys beside it,
  which are where pydantic puts a field's description. So the baseline inlines its own schema, and a test checks that
  every description is present. The agent's tool schemas have no fields like that, so its behaviour isn't changed.
- **Quotes are checked** with the extractor's `check_quote`, the same check the agent's final answers get. Each
  claimed item's status is stored with the verdicts (`quote_status`). A failed quote is kept and still cited, so the
  scorer counts it as fabricated, the same as for any system.
- **Combined in code.** A question's answer is the contracts that meet all of its conditions:
  - A: the category.
  - C pair: both categories.
  - C law: `law_places(value)` contains the place, plus the category.
  - C count: the number of members.
  The citations are the members' quotes, one per condition, so a combined question has a quote for each category.

## Advantages over the agent, stated so the comparison is read correctly

- **It reads every contract in full.** That is the point of the baseline: an upper bound on reading, at full cost.
- **It reads a question's template fields** (type, categories, `meta.place`), not its text; the agent gets only the
  text. A deployed version would have to parse the question first. It never reads `meta.members` (the gold of count
  questions).
- **It doesn't attempt B and D questions yet.** These are recorded as `cannot_attempt`, which the scorer excludes
  rather than scoring as 0. The plan's oracle variant (the right contract's full text, about 50 calls) is left for
  later; TODO step 4 covers A and C.

## Records and cost

- The cache has one line per contract, in `data/runs/baseline__{model}__v1/dev_contracts_run{n}.jsonl`. Each line
  holds verdicts, quote statuses and usage. It is resumable: if the API keeps failing, the run stops without writing
  that contract.
- The question records go in `dev_run{n}.jsonl`, in the scorer's format. They are written only once every contract of
  the corpus has a line, and never over a different existing file.
- **Cost and calls per question** are an equal share of the whole pass over the A and C questions (100 calls / 25
  questions = 4). Summed over questions, they give the pass once. The full pass is in `pass_usage`. How the
  baseline's cost is compared with the agent's (per question or per pass) is decided in TODO step 6.
- **Versioning.** The cache doesn't record which prompt produced a line. So a change to the prompt or schema after a
  result has been seen, including after the 3-contract test, gets a new `baseline.VERSION` and therefore a new
  directory. It is never resumed into v1.
- **Estimate before any run:** 100 calls and about 1.32M input tokens (chars / 4), plus 2k output tokens assumed per
  call. That is about **$0.90** at flash-lite prices, against the plan's $0.50 (input only). A 3-contract test costs
  about $0.03.

## Dev run 1 result (2026-12-24)

- **Test first, then the rest.** A test on 3 contracts (committed in b2ffa0d) found no misses, 6 extra yes answers,
  governing law 3 of 3, and every quote. Its real usage was about 1.1k output tokens per call, with no thinking
  tokens. The other 97 then ran unchanged, with v1.
- **The pass:** 100 calls and **$0.5865**, with 0 failed calls. The model gave 691 quotes, and 7 were not found in the
  contract, so the scorer counts them as fabricated. Records:
  `data/runs/baseline__gemini-3.5-flash-lite__v1/dev_contracts_run1.jsonl` (per contract) and `dev_run1.jsonl` (per
  question).

| Type | Questions | F1 | Precision | Recall | Citation precision | Citation recall | Fabricated |
|---|---|---|---|---|---|---|---|
| A | 15 | 0.78 | 0.81 | 0.78 | 0.72 | 0.89 | 7 |
| C-set | 7 | 0.75 | 0.84 | 0.74 | 0.76 | 0.94 | 2 |
| C-count | 3 | exact 0 of 3; mean abs error 8 (off by −1, +20, +3) | | | 0.43 | | 2 |

- **Weakest recall:** Revenue/Profit Sharing 0.48, Cap On Liability 0.51 and Minimum Commitment 0.53. The model
  says "no" where the labels say yes.
- **Weakest precision:** Post-Termination Services 0.50 and Uncapped Liability 0.62. The model says "yes" too often.
  This is also why C09, the Post-Termination count, is off by +20.
- **C law questions** (C04 California + Non-Compete, C05 Delaware + Revenue/Profit Sharing) have precision 1.0 and
  recall 0.5 and 0.4. The law is right for all 11 gold contracts, so every miss comes from the category.
- **Against the agent:** the only question both have run is A01. The baseline's F1 is 0.97 at about $0.023 (its
  share of the pass); agent v2 smoke run 0 had F1 0.05 at $0.057. The full comparison is TODO step 6.
- **Suspected label error (logged, not changed; not yet checked against the CUAD guidelines):**
  `ABILITYINC_06_15_2020-EX-4.25-SERVICES AGREEMENT`, Post-Termination Services, labelled No. The contract says
  "Upon expiration or termination of this Agreement for any reason, Provider shall promptly: (a) Deliver to Recipient
  all documents, work product, and other materials ...", which reads as a post-termination obligation.

## Known limit: the labels are broader than the questions (checked 2026-12-25)

Some category labels cover more than the committed question wording asks. This limits every system scored against
them, not only the baseline. The labels and the questions stay as they are: gold comes from the labels by script,
and the wording follows CUAD's descriptions. The counts below are a keyword rule applied to the labelled clause text
of the baseline's dev run 1 misses. They are diagnosis only; nothing uses them.

- **Cap On Liability (dev-A02: 53 gold, baseline found 27, missed 26).**
  - **The rule:** a contract counts as "exclusion only" if its labelled clauses mention excluded damage types
    (consequential, incidental, indirect, special, punitive, exemplary, lost profits) and no amount or time limit
    ($, amount, exceed, aggregate, limited to, fees paid, cap, maximum, or a period of days, months or years tied to
    a claim). "Not limited to" and "to the maximum extent" are not counted as limits.
  - **Result:** **20 of the 26 misses** and **22 of the 53 gold contracts** are exclusion only. A stricter first
    version of the rule, which still counted "not limited to" and "maximum extent" as limits, gives 17 and 18.
  - **Why it matters:** the question asks for "a cap or time limit on a party's liability ... such as a maximum
    amount of recovery or a time limit ... to bring claims". A model that reads that strictly says no to a clause
    that only excludes consequential damages.
- **Revenue/Profit Sharing (dev-A10: 27 gold, baseline found 13, missed 14).**
  - **13 of the 14 misses** have labelled clauses that mention royalties, commissions or percentages. The question
    says "share revenue or profit", and a model may not read a royalty or a sales commission as revenue sharing.
  - The 14th is a one-time share bonus (SLINGERBAG consulting agreement).
- **Consequence:** recall on these categories has a ceiling below 1 for any system that follows the question's
  wording. Compare systems on the same questions, as the protocol does, rather than against 1.0.

# The fields-only baseline (2026-12-25, no API calls)

Plan, "Systems compared", 2: what the extracted fields alone can answer. Code: `src/contract_qa/fields_only.py`,
`scripts/run_fields_only.py`; records in `data/runs/fields_only__v1/dev_run1.jsonl`.

- **How it answers.** Each question is a fixed SQL query on the `fields` table, which holds the extractor's v2 run 1
  output with its known errors. No model, no clause search. It is deterministic, so there is one run.
- **What it can attempt.** Only questions whose every category has a field: Governing Law, Expiration Date and
  Termination For Convenience. That is **22 of the 73 dev questions**. The other 51 are `cannot_attempt`, not scored 0.
- **Advantages to keep in mind:**
  - It reads the question's template fields and is given the contract of a single-contract question, so finding the
    contract is not measured. The agent has to find it from the text.
  - **Dev flatters it.** The extractor's prompt was tuned on 20 contracts that are all in the dev corpus (its own F1 was
    0.93 there and 0.83 on test).
- **Rules:** a field without a value is "not found" for one contract and not a member of a set. A "no" cites nothing.
  Review flags are not used, because this baseline can't check a flagged value against the text.
- **Cost:** $0 per question. The extraction behind it is a one-time pass of 100 calls, about $0.50 for the dev corpus.

| Dev, run 1 | Attempted | Result |
|---|---|---|
| A (only A05, Termination For Convenience) | 1 of 15 | F1 0.87 (P 0.78, R 0.97), 38 of 50 citations correct; long-context baseline 0.81 |
| B yes/no (only B05) | 1 of 8 | correct |
| B Governing Law | 8 of 8 | 8 correct |
| B Expiration Date | 8 of 8 | 5 correct, 3 not found (B33, B34, B36) |
| B Renewal Term, Notice Period | 0 of 16 | no field |
| C sets and counts | 0 of 10 | no field for the second condition or the counted category |
| D Governing Law, Expiration Date | 4 of 4 | 4 correct |

- **All 3 wrong answers are contracts CUAD labels "perpetual"** where the extractor gave no expiration date.
- **What it says about the agent:** for a fact that has a field, a SQL query is right most of the time and costs nothing
  per question. The A comparison rests on one question, so it says nothing about A in general.
