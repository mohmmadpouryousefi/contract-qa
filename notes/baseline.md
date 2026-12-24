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
