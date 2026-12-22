# Evaluation foundation: decisions and label log (2026-12-17)

What protocol step 1 (notes/plan.md) produced, and every rule it fixed that the plan left open. **Nothing is frozen
until committed**; the two citation thresholds are explicitly provisional (set on dev runs, committed before test).

## Data (`scripts/download_data.py`)

- CUAD from Hugging Face `theatticusproject/cuad` pinned at revision `a3c393f5` (last modified 2023-01-02):
  `master_clauses.csv`, the 200 texts, `CUAD_v1_README.txt` → `data/raw/cuad/`.
- Extractor data from GitHub at `c29bc49` (the script checks the pin in `uv.lock`): `gold.jsonl` and
  `runs/gemini-3.5-flash-lite__v2/` (200 extractions + review flags) → `data/raw/extractor/`. Byte-identical to
  the extractor checkout's copies.

## Split (`data/processed/split.json`, `split.py`)

The extractor's 20 dev contracts are forced into dev. The other 180 are visited in a `SEED = 42` order and each is
put where the corpora stay most balanced, then pairwise swaps run until none helps. One seed, no seed search.
Balance is over 28 features: Yes per question category, value/D eligibility per value field, set memberships,
nameable, long (≥ median tokens). Result: every feature within 1 between dev and test (imbalance 17).

## Gold derivation (`gold.py`, `values.py`)

**Value categories have three states, not two.** Some contracts have a clause but no answer: "3 years from the
Effective Date" has no computed date (Expiration 36, Renewal 5, Notice 5, Governing Law 4). The plan's "45 notice
answers" and "173 governing law" counted non-empty cells or clauses; with answers that are actually given, the numbers
are 44 and 170. Rules:

- **clause, no answer** → unknown: set questions *ignore* the contract (neither in nor out), and it gets no B or D
  question.
- **answer, no clause** (Renewal 2, Governing Law 1) → counts for sets, but gets no B question (no clause to cite).
- **neither** → eligible for D ("not in the contract").

**Values that can't be scored are skipped, with a reason, and never edited.** Skipped labels get no B question.

| Field | Accepted as format differences | Skipped |
| --- | --- | --- |
| Renewal Term | case, `successine/sucessive/succesive`, `three (3) years`, `perpetual` | renewal counts `3 successive 1 year`, `10 successive 1 year`, `10 1 years` (3); `5 years; 2 years` (1) |
| Notice | `60) days`; `180 days / 6 months` accepts either | `60 days; 180 days` (1) |
| Expiration | extractor's `parse_date`, partial-date rule, `Perpetual` | `[]/[]/[]` ×2, `4/30/[][]`, `09/14/20[]` (4); suspect century (2, below) |
| Governing Law | extractor's `law_places` | several places (7, incl. `England and Wales`, `New York; Massachussets`); `[* * *]`; China + UN Convention (law_places drops China) |

How durations match: weeks are converted to days and years to months. Days and months are never treated as equal. "Successive" must match, so `successive 1 year` ≠ `1 year`.

**The century cases are logged here and not fixed.** A two-digit year can convert to a year before the contract's
earliest known year (agreement date, effective date, or EDGAR filing date in the file name). Such a label is left
out of value questions:

- `RgcResourcesInc_20151216_8-K_EX-10.3_…_Franchise Agreement`: `1/1/36` → 1936, contract from 2015 (clause: "twenty (20) years, commencing on January 1, 2016").
- `GpaqAcquisitionHoldingsInc_20200123_S-4A_EX-10.6_…_License Agreement`: `12/31/34` → 1934, filed 2020 (clause: "December 31, 2034").

## Party names (`names.py`)

The rule is the plan's, with one fix. Three labels are wrapped whole in parentheses, and `parse_parties` reads them as one empty name, so they are unwrapped first. Result: **189 with two names, 10 with one, 1 with none**, all unique by reference. The plan gave 186 / 8 / 6, but its step-1 scratch code wasn't saved, so the difference can't be traced. All 20 extractor-dev contracts are nameable.

Document types are used as labelled, including CUAD's truncated names ("INTELLECTUAL PROPERTY AGREEMENT, d", "MANUFACTURING, DESIGN AND MARKETING AGREEMENT (t") and capitals. Typos ("Kriomic", "Pifzer") stay.

## Questions (`questions.py`, `data/questions/dev_v1.jsonl`)

There are 73 per corpus: A 15, B 40, C 10, D 8. The wording is one base-form predicate per category, written from the
README descriptions and shared by A ("Which contracts …?"), B ("Does … …?") and C. Generation is deterministic in
(corpus contracts, seed). Test questions are generated only at protocol step 4: `make_questions.py --corpus test`
refuses without `--i-have-committed-the-decision-criteria`, and the tests check test-corpus *labels* only.

- **A:** every category with ≥ 20 Yes in the corpus (all 15 in both corpora; the minimum is 22).
- **B yes/no:** 8 distinct categories, 4 Yes and 4 No.
- **B values:** 8 per field, from contracts with a scorable answer and a clause. **At most 4 of the 8 may share one gold value.** 20 of 30 dev renewals are "successive 1 year", and the first draw was 8 of 8, which a constant answer would have solved.
- **C:**
  - two sets: renewal term present, notice period present;
  - three "governed by {law} law and {category}" sets, one for each of the corpus's three most common laws;
  - two category pairs from the plan's groups: Cap + Uncapped, Anti-Assignment + Change of Control;
  - three counts.
  - Every set has ≥ 3 members. If a corpus can't support a template as specified, the generator raises instead of dropping or shrinking the question. The tests check this on the test corpus's labels.
- **A "perpetual initial term" set was tried and dropped.** CUAD's `perpetual` expiration means "until terminated or until some event" ("until the expiration of the Royalty Term"). Similar event-based clauses are labelled clause-without-answer instead. No honest wording matches that gold: "no expiration date" also covers the 18 dev contracts with no term clause at all, and the gold counts those as No. Single-contract expiration questions still accept `perpetual` as an answer.
- **D (deviation from the plan's example):** 2 per value field, using the *same templates as B*, on contracts with neither clause nor answer. The plan's example, "How is liability capped in …" for a No contract, would need a template used only for D, and that template alone would signal "not found". Yes/No categories answered No are already covered by the B yes/no questions with gold "no" (4 of 8).

## Scoring (`answers.py`, `score.py`)

- **The final answer is a discriminated union.** The kinds are `contracts`, `yes_no`, `governing_law`, `date`, `duration`, `count` and `not_found`, and every answer carries citations `[{doc_id, quote}]`. A final answer that fails validation counts as an error.
- **How `not_found` and wrong answers are treated:**
  - `not_found` counts as "no" on a yes/no question and as an empty set on a set question.
  - On B questions it counts as an abstention, and that is reported.
  - On D questions, any answer other than `not_found` is a hallucination.
  - An answer of the wrong kind is wrong.
- **Citations are located in the extractor's normalized text** (`verify.normalize`). The steps:
  1. Exact match first, keeping every occurrence.
  2. If that fails, `check_quote`'s fuzzy "near" match (≥ 90) is tried, and `partial_ratio_alignment` gives the location.
  3. A quote not found by either step counts as **fabricated**.

  A citation is correct only when all of the following hold:
  - it is in a contract of the gold answer;
  - for at least one of the question's categories, judged on that category's spans alone:
    - it overlaps the gold spans;
    - at least `MIN_INSIDE_SHARE` of its characters fall inside them;
  - it is no longer than `MAX_CITATION_CHARS`;
  - it is at least `MIN_QUOTE_CHARS` = 30 characters long, **or** it is exactly one whole gold clause (a snippet
    without `<omitted>`).

  Citations of ignored contracts are left out.
- **Minimum quote length (added 2026-12-22).** Before this rule, citing "the" scored as a correct citation, because
  "the" occurs inside the right clause. The value 30 comes from the labels, not from runs: only 3 of the 2,729
  whole clauses in the question categories are shorter ("south dakota", "1 april 2009", "contract end:
  04-01-08"), and those are exempt as whole clauses. Fragments of `<omitted>` snippets ("project.", "during the
  term,") are not whole clauses and get no exemption.
- **Citation recall needs one correct citation per category (added 2026-12-22).** A returned gold contract counts as
  cited only when every category of the question that has a clause in that contract is covered by a correct
  citation. Before, for "governed by New York law and …", citing only the governing-law clause counted as cited.
  A category with an answer but no clause (Governing Law, 1 contract) can't be cited, so it isn't required. On
  the dev questions, citing only one clause per contract now gets recall 0 on C03–C05 and C07, and 11/23 on C06,
  where Cap and Uncapped Liability often share a clause.
- **`successive` is required in a duration answer (added 2026-12-22).** It used to default to false, so an answer
  that left it out was silently read as "1 year" and marked wrong against "successive 1 year" (6 of the 8 dev
  renewal questions). Leaving it out now makes the final answer invalid, which is scored as an error with the
  reason in `problem`. A notice period is always `successive: false`.
- **Counts report how far off they are (added 2026-12-22).** Exact match stays the `correct` metric. Matching
  exactly, say, 38 of 100 contracts is rare, so every system would likely score near 0 and the metric would say
  little. Each count row also gets a signed error, an absolute error and a relative error (|pred − gold| / gold;
  gold ≥ 3). `not_found` counts as 0, as it is an empty set on set questions. Other answer kinds and errors have
  no number: they are left out of the error means and counted in `count_answered`.
- **Doc IDs match on the extractor's join key** (`cuad.key`: lowercase letters and digits only; unique across the 200). This applies to answer sets, citations and run-to-run comparison. The IDs are long CUAD file names, so a case or spacing slip in one is a format difference, not a wrong contract or a fabricated citation.
- **Repeated gold parts:** 28 of the 3,105 parts in the question categories occur more than once in their contract. 6 are short `<omitted>` fragments ("During the Term,", "PROJECT."). Every occurrence counts as gold, as the plan says. The inside-share rule keeps a short fragment from validating a longer quote, so no extra rule is needed.
- **These two thresholds are PROVISIONAL, to be set on dev:** `MIN_INSIDE_SHARE = 0.5` and `MAX_CITATION_CHARS = 2000`. Gold clause parts have a p99 of 1,455 characters, and only 6 of 3,105 are longer than 2,000.
- **Reporting:**
  - Per group, never pooled: A, B-yes_no, B-value (with per-field rows), C-set, C-count, D.
  - Stability is pairwise and uses the scorer's matching.
  - The paired bootstrap resamples questions; each question's score is its mean over runs, and only questions every system attempted are used.
  - "cannot_attempt" is excluded and counted, not scored 0. A subtype that a system can't attempt at all stays in the table with its counts.
- **The end-to-end check** (`tests/test_data.py`): answering every dev question with its gold scores 1.0 on every metric, and all of its runs are stable. Each contract cites the shortest acceptable gold part of every category of the question.

## Still open before the freeze (protocol step 3)

- Set `MIN_INSIDE_SHARE` and `MAX_CITATION_CHARS` from dev runs.
- Choose the decision criteria and the margin M after the dev CI widths are known.
- The tool-use labelled subset isn't built yet; it is diagnostics only.
