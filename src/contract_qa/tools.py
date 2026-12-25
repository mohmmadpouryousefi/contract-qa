"""The agent's three read tools, as plain Python over one corpus database (db.reader_conn).

- query_contracts: read-only SQL over the extracted fields and review flags.
- search_clauses: keyword search over the clause table (Postgres full text, ranked). Vector search is added later,
  after an embedding run is approved.
- get_clause: full text of a chunk, its offsets and position, and optionally its neighbours.
- check_contracts (agent v3): a model judges every contract's best chunks for a query against one criterion
  (checks.Checker); answer_from_checks turns check results into a FinalAnswer in code.

Every tool returns a JSON-safe dict; a bad call returns {"error": ...} instead of raising, so the model can fix it.
Each call starts with RESET ALL, so a SET in the model's SQL can't outlive the call (the role's defaults, read-only
and a 5 s timeout, come back); privileges (SELECT only, this corpus only) hold regardless. A result is cut to at most
MAX_RESULT_CHARS of JSON, with a note, because the whole history is sent again every turn.
"""

import datetime as dt
import decimal
import json
import re

import psycopg
from contract_extractor.verify import check_quote, normalize
from psycopg import sql as pgsql

from contract_qa import bm25, checks
from contract_qa.cuad import key

ROW_LIMIT = 200
SEARCH_LIMIT = 30           # results per call; one_per_contract allows up to MAX_CONTRACT_RESULTS
DEFAULT_SEARCH_RESULTS = 10
MAX_CONTRACT_RESULTS = 100  # one_per_contract: every contract of a corpus, by default
SNIPPET_CHARS = 400
# Excerpts around the matching words (Postgres ts_headline, no markup: verbatim text, checked by the scorer's locate on
# every dev chunk). Shorter for one_per_contract, so 100 contracts fit in MAX_RESULT_CHARS.
EXCERPT = {"chars": SNIPPET_CHARS,
           "opts": 'StartSel="", StopSel="", MaxWords=60, MinWords=30, ShortWord=0, MaxFragments=0'}
CONTRACT_EXCERPT = {"chars": 250,
                    "opts": 'StartSel="", StopSel="", MaxWords=35, MinWords=15, ShortWord=0, MaxFragments=0'}
MAX_CONTEXT = 3
MAX_RESULT_CHARS = 40_000   # about 10k tokens; one_per_contract over 100 contracts fits (tested)
QUERY_RE = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)

SCHEMA_DOC = """Tables (PostgreSQL, read-only):
contracts(doc_id text, parties text, n_chars int, n_chunks int)
  doc_id is the contract's file name and contains its document type, e.g.
  'ACCURAYINC_09_01_2010-EX-10.31-DISTRIBUTOR AGREEMENT'. parties: extracted names and aliases, '; '-joined.
fields(doc_id, field, value jsonb, value_text, year, month, day, perpetual, places text[], bool_value, quote,
       flags text[], flagged)
  One row per contract and field. field is one of parties, agreement_date, effective_date, expiration_date,
  governing_law, termination_for_convenience. Values are NULL when the contract doesn't state them.
  Dates: year/month/day as given (month, day may be NULL); expiration_date has perpetual = true for no fixed end.
  governing_law: places is lower case, e.g. '{new york}'. termination_for_convenience: bool_value.
  These fields were extracted by a model and contain errors. flagged = true (flags lists why) means the value
  should be checked against the contract text before you rely on it.
chunks(chunk_id int, doc_id, ord int, start_char int, end_char int, text)
  The contract texts split into passages; ord is the position in the contract, from 0. Prefer search_clauses
  and get_clause for reading them."""


def jsonable(v):
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, dict):
        return {k: jsonable(x) for k, x in v.items()}
    return v


ZERO_USAGE = {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cost_usd": 0.0, "wall_s": 0.0}


class Tools:
    def __init__(self, conn: psycopg.Connection | None, checker: "checks.Checker | None" = None):
        self.conn, self.checker = conn, checker
        self._texts: dict[str, str] | None = None
        self._bm25: dict | None = None  # corpus statistics for BM25: n, avgdl, dl per chunk, df per lexeme
        self.qstate: dict | None = None

    # ---------- query_contracts ----------

    def query_contracts(self, sql: str) -> dict:
        """Run one read-only SQL query; at most ROW_LIMIT rows are returned."""
        if not QUERY_RE.match(sql):
            return {"error": "use one SELECT (or WITH ... SELECT) statement"}
        try:
            with self.conn.cursor() as cur:
                cur.execute(sql)
                if cur.description is None:
                    return {"error": "not a query: use one SELECT statement"}
                rows = cur.fetchmany(ROW_LIMIT + 1)
                columns = [d.name for d in cur.description]
        except psycopg.Error as e:
            return {"error": f"{type(e).__name__}: {str(e).strip()}"}
        return {"columns": columns, "rows": [jsonable(list(r)) for r in rows[:ROW_LIMIT]],
                "truncated": len(rows) > ROW_LIMIT}

    # ---------- search_clauses ----------

    def search_clauses(self, query: str, doc_ids: list[str] | None = None, limit: int | None = None,
                       one_per_contract: bool = False, match: str = "any") -> dict:
        """Keyword search over the clause chunks, best first.

        match="any": chunks with any of the words, ranked by how many and how often (stemmed, stop words dropped).
        match="all": web-search syntax: every word, "quoted phrases", -excluded words.
        one_per_contract: only each contract's best chunk, so one call covers the corpus (default: every
        matching contract, up to MAX_CONTRACT_RESULTS).

        Each result's text is an excerpt around the matching words (verbatim contract text, so it can be quoted) when
        the chunk is longer than SNIPPET_CHARS; get_clause gives the whole chunk. `matching` counts every matching
        contract (one_per_contract) or chunk, so the model can tell when there is more than it got."""
        cap = MAX_CONTRACT_RESULTS if one_per_contract else SEARCH_LIMIT
        default = MAX_CONTRACT_RESULTS if one_per_contract else DEFAULT_SEARCH_RESULTS
        limit = max(1, min(int(limit if limit is not None else default), cap))
        if match == "all":
            tsquery = pgsql.SQL("websearch_to_tsquery('english', %(q)s)")
            q = query
        elif match == "any":
            words = re.findall(r"[A-Za-z0-9]+", query)
            if not words:
                return {"error": "the query has no words"}
            tsquery = pgsql.SQL("to_tsquery('english', %(q)s)")
            q = " | ".join(words)
        else:
            return {"error": "match must be 'any' or 'all'"}
        where = pgsql.SQL("tsv @@ query") + (
            pgsql.SQL(" AND doc_id = ANY(%(docs)s)") if doc_ids else pgsql.SQL(""))
        hits = pgsql.SQL(
            "SELECT chunk_id, doc_id, ord, text, ts_rank(tsv, query, 1) AS score FROM chunks, {tsquery} query "
            "WHERE {where}").format(tsquery=tsquery, where=where)
        if one_per_contract:
            hits = pgsql.SQL("SELECT DISTINCT ON (doc_id) * FROM ({hits}) h ORDER BY doc_id, score DESC, ord"
                             ).format(hits=hits)
        excerpt = CONTRACT_EXCERPT if one_per_contract else EXCERPT
        stmt = pgsql.SQL(
            "SELECT chunk_id, doc_id, ord, score, length(text) > %(chars)s, "
            "CASE WHEN length(text) > %(chars)s THEN ts_headline('english', text, {tsquery}, %(opts)s) ELSE text END, "
            "matching FROM (SELECT *, count(*) OVER () AS matching FROM ({hits}) m "
            "ORDER BY score DESC, doc_id, ord LIMIT %(limit)s) b ORDER BY score DESC, doc_id, ord"
        ).format(tsquery=tsquery, hits=hits)
        params = {"q": q, "docs": doc_ids, "limit": limit, "chars": excerpt["chars"], "opts": excerpt["opts"]}
        try:
            rows = self.conn.execute(stmt, params).fetchall()
        except psycopg.Error as e:
            return {"error": f"{type(e).__name__}: {str(e).strip()}"}
        results = [{"chunk_id": cid, "doc_id": doc, "ord": o, "score": round(float(sc), 4), "excerpt": cut, "text": t}
                   for cid, doc, o, sc, cut, t, _ in rows]
        matching = rows[0][-1] if rows else 0
        unit = "contracts" if one_per_contract else "chunks"
        out = {"matching": f"{matching} {unit}", "results": results}
        if matching > len(results):
            out["more"] = (f"{matching - len(results)} more {unit} match than returned; raise limit"
                           + (f" (at most {cap})" if limit < cap else "") + " or narrow the query")
        if any(r["excerpt"] for r in results):
            out["note"] = "excerpt = true: the text is the part of the chunk around the matching words; get_clause " \
                          "gives the whole chunk"
        return out

    # ---------- get_clause ----------

    def get_clause(self, chunk_id: int | None = None, doc_id: str | None = None, ord: int | None = None,
                   context: int = 0) -> dict:
        """Full text of a chunk (by chunk_id, or by doc_id and ord), with `context` neighbours on each side."""
        context = max(0, min(int(context), MAX_CONTEXT))
        if chunk_id is not None:
            row = self.conn.execute("SELECT doc_id, ord FROM chunks WHERE chunk_id = %s", [int(chunk_id)]).fetchone()
            if row is None:
                return {"error": f"no chunk {chunk_id}"}
            doc_id, ord = row
        elif doc_id is not None and ord is not None:
            ord = int(ord)
        else:
            return {"error": "give chunk_id, or doc_id and ord"}
        n = self.conn.execute("SELECT n_chunks FROM contracts WHERE doc_id = %s", [doc_id]).fetchone()
        if n is None:
            return {"error": f"no contract {doc_id!r}"}
        rows = self.conn.execute(
            "SELECT chunk_id, ord, start_char, end_char, text FROM chunks WHERE doc_id = %s AND ord BETWEEN %s AND %s "
            "ORDER BY ord", [doc_id, ord - context, ord + context]).fetchall()
        if not any(r[1] == ord for r in rows):
            return {"error": f"{doc_id!r} has chunks 0 to {n[0] - 1}"}
        return {"doc_id": doc_id, "n_chunks": n[0],
                "chunks": [{"chunk_id": c, "ord": o, "start_char": s, "end_char": e, "text": t}
                           for c, o, s, e, t in rows]}

    # ---------- quote check (not a model tool: run on the final answer) ----------

    def contract_texts(self) -> dict[str, str]:
        """doc_id -> the contract's text, normalized as the scorer does (joined chunks normalize to the same text as
        the raw file: checked on every dev contract). Loaded once per Tools."""
        if self._texts is None:
            texts: dict[str, list[str]] = {}
            for doc_id, text in self.conn.execute("SELECT doc_id, text FROM chunks ORDER BY doc_id, ord"):
                texts.setdefault(doc_id, []).append(text)
            self._texts = {d: normalize(" ".join(t)) for d, t in texts.items()}
        return self._texts

    def verify_quotes(self, citations: list[dict]) -> list[str]:
        """One problem per citation whose quote isn't in the contract it cites, by the extractor's check_quote
        (verbatim, or near after normalizing, as the scorer locates it). Uses only the contract texts, no gold. If
        the quote is verbatim in other contracts, the problem names them (a wrong doc_id)."""
        texts = self.contract_texts()
        by_key = {key(d): d for d in texts}
        problems = []
        for c in citations:
            doc_id = by_key.get(key(c["doc_id"]))
            if doc_id is None:
                problems.append(f"{c['doc_id']!r} is not a contract of this corpus")
                continue
            status, _ = check_quote(c["quote"], texts[doc_id])
            if status in ("verified", "near"):
                continue
            quote = normalize(c["quote"] or "")
            elsewhere = [d for d, t in texts.items() if d != doc_id and quote and quote in t]
            problem = f"quote not found in {doc_id!r}: {c['quote'][:120]!r}"
            if elsewhere:
                problem += f" (it is in {', '.join(repr(d) for d in elsewhere[:3])})"
            problems.append(problem)
        return problems

    # ---------- check_contracts (agent v3) ----------

    def begin(self, qid, settings: "checks.Settings" = checks.DEFAULT_SETTINGS) -> None:
        """Start a question: check ids, verdicts and the checks' usage are kept per question; settings (the agent
        version's retrieval and check version, checks.SETTINGS) apply to its checks."""
        self.qstate = {"qid": qid, "settings": settings, "checks": {}, "usage": dict(ZERO_USAGE), "calls": 0.0,
                       "cached_calls": 0.0,
                       "counted": set()}  # verdict cache keys already in this question's usage

    def end(self) -> dict:
        state, self.qstate = self.qstate, None
        if state is None:
            return {"checks": {}, "usage": dict(ZERO_USAGE), "calls": 0.0, "cached_calls": 0.0}
        state.pop("counted", None)
        state.pop("settings", None)
        return state

    def corpus_doc_ids(self) -> list[str]:
        return [d for (d,) in self.conn.execute("SELECT doc_id FROM contracts ORDER BY doc_id")]

    def ranked_chunks(self, query: str, doc_ids: list[str], k: int, ranking: str = "ts_rank") -> dict[str, list[dict]]:
        """doc_id -> its k best chunks for the query, best first (ties by chunk order). Contracts with no matching
        chunk are absent.

        ts_rank: match any word, ranked by ts_rank as search_clauses (agent v3 and v4).
        bm25: the query's distinct English lexemes, ranked by bm25.score with statistics from this corpus (v5)."""
        if ranking == "bm25":
            return self._bm25_ranked(query, doc_ids, k)
        if ranking != "ts_rank":
            raise ValueError(f"unknown ranking {ranking!r}")
        words = re.findall(r"[A-Za-z0-9]+", query)
        if not words:
            return {}
        rows = self.conn.execute(
            "SELECT doc_id, chunk_id, ord, text FROM (SELECT doc_id, chunk_id, ord, text, row_number() OVER "
            "(PARTITION BY doc_id ORDER BY ts_rank(tsv, query, 1) DESC, ord) AS rn FROM chunks, "
            "to_tsquery('english', %(q)s) query WHERE tsv @@ query AND doc_id = ANY(%(docs)s)) r "
            "WHERE rn <= %(k)s ORDER BY doc_id, rn", {"q": " | ".join(words), "docs": doc_ids, "k": k}).fetchall()
        out: dict[str, list[dict]] = {}
        for doc_id, chunk_id, o, text in rows:
            out.setdefault(doc_id, []).append({"chunk_id": chunk_id, "ord": o, "text": text})
        return out

    def bm25_stats(self, lexemes: list[str]) -> dict:
        """The corpus's chunk count, mean and per-chunk lengths (positions in tsv), and df of the given lexemes."""
        if self._bm25 is None:
            dl = dict(self.conn.execute(
                "SELECT chunk_id, (SELECT coalesce(sum(array_length(positions, 1)), 0) FROM unnest(tsv)) "
                "FROM chunks").fetchall())
            self._bm25 = {"n": len(dl), "avgdl": sum(dl.values()) / len(dl), "dl": dl, "df": {}}
        df = self._bm25["df"]
        for lex in lexemes:
            if lex not in df:
                df[lex] = self.conn.execute("SELECT count(*) FROM chunks WHERE tsv @@ to_tsquery('simple', %s)",
                                            [tsquery_term(lex)]).fetchone()[0]
        return self._bm25

    def _bm25_ranked(self, query: str, doc_ids: list[str], k: int) -> dict[str, list[dict]]:
        lexemes = sorted({lex for (lex,) in self.conn.execute(
            "SELECT lexeme FROM unnest(to_tsvector('english', %s))", [query])})
        if not lexemes:
            return {}
        stats = self.bm25_stats(lexemes)
        rows = self.conn.execute(
            "SELECT c.chunk_id, c.doc_id, c.ord, c.text, u.lexeme, array_length(u.positions, 1) "
            "FROM chunks c, unnest(c.tsv) u WHERE c.tsv @@ to_tsquery('simple', %(q)s) AND c.doc_id = ANY(%(docs)s) "
            "AND u.lexeme = ANY(%(lex)s)",
            {"q": " | ".join(tsquery_term(lex) for lex in lexemes), "docs": doc_ids, "lex": lexemes}).fetchall()
        chunks: dict[int, dict] = {}
        for chunk_id, doc_id, o, text, lex, tf in rows:
            c = chunks.setdefault(chunk_id, {"chunk_id": chunk_id, "doc_id": doc_id, "ord": o, "text": text, "tf": {}})
            c["tf"][lex] = tf
        by_doc: dict[str, list[tuple]] = {}
        for c in chunks.values():
            sc = bm25.score(c["tf"], stats["dl"][c["chunk_id"]], stats["avgdl"], stats["df"], stats["n"])
            by_doc.setdefault(c["doc_id"], []).append((-sc, c["ord"], c))
        return {d: [{"chunk_id": c["chunk_id"], "ord": c["ord"], "text": c["text"]} for _, _, c in sorted(xs)[:k]]
                for d, xs in sorted(by_doc.items())}

    def top_chunks(self, query: str, doc_ids: list[str], k: int = checks.TOP_K,
                   ranking: str = "ts_rank") -> dict[str, list[dict]]:
        """doc_id -> its k best chunks for the query (ranked_chunks), shown in contract order. Contracts with no
        matching chunk are absent."""
        return {d: sorted(cs, key=lambda c: c["ord"]) for d, cs in self.ranked_chunks(query, doc_ids, k, ranking).items()}

    def check_contracts(self, criterion: str, query: str, doc_ids: list[str] | None = None,
                        recheck_no_match_of: str | None = None) -> dict:
        """Judge every contract (or the given ones, or the no_match contracts of an earlier check) against the
        criterion, from its best chunks for the query (ranking and number from the question's settings). Returns a check_id and counts; the verdicts are kept
        for answer_from_checks and the record."""
        if self.checker is None or self.qstate is None:
            return {"error": "check_contracts is not available"}
        state = self.qstate
        if len(state["checks"]) >= checks.MAX_CHECKS:
            return {"error": f"at most {checks.MAX_CHECKS} checks per question; answer from the checks you have"}
        if not criterion.strip() or not re.search(r"[A-Za-z0-9]", query):
            return {"error": "give a criterion and a query with words"}
        corpus = self.corpus_doc_ids()
        unknown = []
        if recheck_no_match_of is not None:
            earlier = state["checks"].get(recheck_no_match_of)
            if earlier is None:
                return {"error": f"no check {recheck_no_match_of!r}; check ids so far: {sorted(state['checks'])}"}
            scope = [v["doc_id"] for v in earlier["verdicts"] if v["status"] == "no_match"]
        elif doc_ids:
            by_key = {key(d): d for d in corpus}
            scope = sorted({by_key[key(d)] for d in doc_ids if key(d) in by_key})
            unknown = [d for d in doc_ids if key(d) not in by_key]
        else:
            scope = corpus
        settings = state["settings"]
        chunks = self.top_chunks(query, scope, k=settings.top_k, ranking=settings.ranking)
        judged = self.checker.judge(state["qid"], criterion, query, chunks, check_version=settings.check_version)
        texts = self.contract_texts()
        verdicts = []
        for doc_id in scope:
            if doc_id not in chunks:
                verdicts.append({"doc_id": doc_id, "status": "no_match"})
                continue
            v = judged[doc_id]
            cache_key = self.checker.key(state["qid"], criterion, query, doc_id, settings.check_version)
            if cache_key not in state["counted"]:  # a check repeated within the question is paid once
                state["counted"].add(cache_key)
                for k in ZERO_USAGE:
                    state["usage"][k] += v["usage"].get(k) or 0
                state["calls"] += v["calls"]
                if v["cached"]:
                    state["cached_calls"] += v["calls"]
            row = {"doc_id": doc_id, "status": "error" if v["meets"] is None else "yes" if v["meets"] else "no",
                   "quote": v["quote"], "error": v["error"], "cached": v["cached"],
                   "chunk_ids": [c["chunk_id"] for c in chunks[doc_id]]}
            if "reason" in v:  # check prompt c3
                row["reason"] = v["reason"]
            if row["status"] == "yes":
                row["quote_status"] = check_quote(v["quote"], texts[doc_id])[0]
                if row["quote_status"] not in ("verified", "near"):
                    quote = normalize(v["quote"] or "")
                    row["quote_in"] = [d for d, t in texts.items() if d != doc_id and quote and quote in t][:3]
            verdicts.append(row)
        check_id = f"K{len(state['checks']) + 1}"
        state["checks"][check_id] = {"criterion": criterion, "query": query, "doc_ids": doc_ids,
                                     "recheck_no_match_of": recheck_no_match_of, "verdicts": verdicts}
        by = {s: [v["doc_id"] for v in verdicts if v["status"] == s] for s in ("yes", "no", "no_match", "error")}
        bad_quotes = sum(v.get("quote_status") not in (None, "verified", "near") for v in verdicts)
        out = {"check_id": check_id, "contracts": len(scope), "judged": len(chunks), "yes": len(by["yes"]),
               "no": len(by["no"]), "no_match": len(by["no_match"]), "failed": len(by["error"]),
               "quotes_not_found": bad_quotes, "yes_doc_ids": by["yes"], "no_match_doc_ids": by["no_match"]}
        if unknown:
            out["unknown_doc_ids"] = unknown
        if by["no_match"]:
            out["note"] = ("no_match contracts have no passage with any query word and were not judged; if the "
                           "criterion can be worded differently, check them with recheck_no_match_of and other words")
        return out

    def check_condition(self, criterion: str, query: str, condition: int, doc_ids: list[str] | None = None) -> dict:
        """check_contracts for agent v6: every check belongs to a numbered condition of the question, and a condition
        is judged once. A second check of the same condition is refused unless the first judged no contract at all.
        Different conditions may cover the same contracts."""
        if self.qstate is not None:
            condition = int(condition)
            same = [k for k, c in self.qstate["checks"].items() if c["condition"] == condition
                    and any(v["status"] != "no_match" for v in c["verdicts"])]
            if same:
                return {"error": f"condition {condition} was already checked ({same[0]}); a condition is checked once. "
                                 "Use that check, or give the next number if this is another condition of the question"}
        out = self.check_contracts(criterion, query, doc_ids)
        if "check_id" in out:
            self.qstate["checks"][out["check_id"]]["condition"] = condition
            if "note" in out:
                out["note"] = "no_match contracts have no passage with any query word and were not judged"
        return out

    def answer_from_check_ids(self, kind: str, check_ids: list[str]) -> dict:
        """answer_from_checks for agent v6: one check_id per condition, so there is no union of checks."""
        if not isinstance(check_ids, list) or not check_ids or not all(isinstance(k, str) for k in check_ids):
            return {"error": "check_ids: a non-empty list with one check_id per condition"}
        known = (self.qstate or {"checks": {}})["checks"]
        numbers = [known[k]["condition"] for k in check_ids if k in known]
        if len(set(numbers)) < len(numbers):
            return {"error": "check_ids: give one check_id per condition, not two checks of the same condition"}
        return self.answer_from_checks(kind, [[k] for k in check_ids])

    def answer_from_checks(self, kind: str, conditions: list[list[str]]) -> dict:
        """A FinalAnswer dict built in code: the contracts that meet every condition (a condition is met if any of
        its checks said yes), cited with each condition's quote; or their number for kind "count". Quotes are kept as
        the checker gave them (a quote not found in its contract is counted as fabricated by the scorer)."""
        state = self.qstate or {"checks": {}}
        if kind not in ("contracts", "count"):
            return {"error": "kind must be 'contracts' or 'count'"}
        if not conditions or not all(isinstance(c, list) and c for c in conditions):
            return {"error": "conditions: a non-empty list of conditions, each a non-empty list of check_ids"}
        missing = sorted({k for c in conditions for k in c if k not in state["checks"]})
        if missing:
            return {"error": f"unknown check ids {missing}; check ids so far: {sorted(state['checks'])}"}
        met = []
        for condition in conditions:
            quotes: dict[str, str | None] = {}
            for check_id in condition:
                for v in state["checks"][check_id]["verdicts"]:
                    if v["status"] == "yes" and quotes.get(v["doc_id"]) is None:
                        quotes[v["doc_id"]] = v["quote"]
            met.append(quotes)
        members = sorted(set(met[0]).intersection(*met[1:]))
        citations = [{"doc_id": d, "quote": m[d]} for d in members for m in met if m[d]]
        answer = {"kind": "count", "value": len(members)} if kind == "count" else {"kind": "contracts",
                                                                                   "doc_ids": members}
        return {"answer": answer, "citations": citations}

    # ---------- dispatch ----------

    def call(self, name: str, args: dict) -> dict:
        once = self.qstate is not None and self.qstate["settings"].one_check_per_condition
        fn = {"query_contracts": self.query_contracts, "search_clauses": self.search_clauses,
              "get_clause": self.get_clause,
              "check_contracts": self.check_condition if once else self.check_contracts}.get(name)
        if fn is None:
            return {"error": f"unknown tool {name!r}"}
        try:
            if self.conn is not None:
                self.conn.execute("RESET ALL")
            return cap(fn(**args))
        except (TypeError, ValueError) as e:  # wrong or missing arguments
            return {"error": f"bad arguments for {name}: {e}"}
        except psycopg.Error as e:
            return {"error": f"{type(e).__name__}: {str(e).strip()}"}


def tsquery_term(lexeme: str) -> str:
    """A lexeme as a quoted tsquery operand (matched as is, never read as an operator)."""
    return "'" + lexeme.replace("'", "''") + "'"


def cap(result: dict, max_chars: int = MAX_RESULT_CHARS) -> dict:
    """Drop items from the end of the result's list until its JSON fits, and say so."""
    if len(json.dumps(result)) <= max_chars:
        return result
    key = next((k for k in ("rows", "results", "chunks") if isinstance(result.get(k), list)), None)
    if key is None:
        return {"error": f"result over {max_chars} characters; narrow the request"}
    items, total = list(result[key]), len(result[key])
    while items and len(json.dumps({**result, key: items})) > max_chars - 200:
        items.pop()
    return {**result, key: items, "cut": f"only the first {len(items)} of {total} {key} fit in one result; narrow "
                                         f"the request or ask for fewer"}


TOOL_SPECS = [
    {"name": "query_contracts",
     "description": f"Run one read-only SQL SELECT over the extracted contract fields (at most {ROW_LIMIT} "
                    f"rows).\n{SCHEMA_DOC}",
     "parameters": {"type": "object", "properties": {"sql": {"type": "string", "description": "One SELECT query"}},
                    "required": ["sql"]}},
    {"name": "search_clauses",
     "description": "Keyword search over the contract texts, split into passages (chunks). Returns the best "
                    "chunks with chunk_id, doc_id, position (ord) and their text (an excerpt around the matching "
                    "words if the chunk is long), and how many chunks or contracts match in all.",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string", "description": "Words to look for, e.g. 'limitation of liability'"},
         "doc_ids": {"type": "array", "items": {"type": "string"},
                     "description": "Search only these contracts (optional)"},
         "limit": {"type": "integer",
                   "description": f"Number of results (default {DEFAULT_SEARCH_RESULTS}, at most {SEARCH_LIMIT}; "
                                  f"with one_per_contract: default and maximum {MAX_CONTRACT_RESULTS}, every "
                                  "contract of the corpus)"},
         "one_per_contract": {"type": "boolean",
                              "description": "Return only each contract's best chunk: covers every matching "
                                             "contract in one call"},
         "match": {"type": "string", "enum": ["any", "all"],
                   "description": "'any' (default): chunks with any of the words, best first. 'all': every word "
                                  "must occur; supports \"quoted phrases\" and -excluded words"}},
         "required": ["query"]}},
    {"name": "get_clause",
     "description": "Full text of one chunk, with its character offsets in the contract and optional neighbouring "
                    "chunks. Give chunk_id, or doc_id and ord (ord 0 is the start of the contract).",
     "parameters": {"type": "object", "properties": {
         "chunk_id": {"type": "integer"},
         "doc_id": {"type": "string"},
         "ord": {"type": "integer"},
         "context": {"type": "integer", "description": f"Neighbouring chunks on each side (0 to {MAX_CONTEXT})"}}}},
]

CHECK_SPEC = {
    "name": "check_contracts",
    "description": f"For 'which contracts' and 'how many contracts' questions. For every contract (or only doc_ids, or "
                   f"only the no_match contracts of an earlier check), code takes the {checks.TOP_K} passages that best "
                   "match the query, and a model decides whether they show that the contract meets the criterion, "
                   "with a verbatim quote. Returns a check_id, the contracts that meet it (yes_doc_ids), counts, and "
                   "the contracts with no passage matching the query (no_match: not judged). At most "
                   f"{checks.MAX_CHECKS} checks per question.",
    "parameters": {"type": "object", "properties": {
        "criterion": {"type": "string",
                      "description": "What a contract must contain, in the question's own words, e.g. 'requires a "
                                     "party's consent or notice for the contract to be assigned to a third party'"},
        "query": {"type": "string", "description": "Keywords that passages about it would contain, e.g. 'assign "
                                                   "assignment consent transfer'"},
        "doc_ids": {"type": "array", "items": {"type": "string"},
                    "description": "Check only these contracts (optional; default: every contract)"},
        "recheck_no_match_of": {"type": "string",
                                "description": "A check_id: check only that check's no_match contracts, e.g. with "
                                               "other words (optional)"}},
        "required": ["criterion", "query"]}}

FINAL_FROM_CHECKS_SPEC = {
    "name": "final_answer_from_checks",
    "description": "Finish a 'which contracts' or 'how many contracts' question from your checks, instead of "
                   "final_answer: code lists the contracts that meet every condition, with the checks' quotes as "
                   "citations, or counts them. Call it once, at the end.",
    "parameters": {"type": "object", "properties": {
        "kind": {"type": "string", "enum": ["contracts", "count"],
                 "description": "'contracts' for which contracts, 'count' for how many"},
        "conditions": {"type": "array", "items": {"type": "array", "items": {"type": "string"}},
                       "description": "One entry per condition of the question, each a list of check_ids: a "
                                      "contract meets the condition if any of those checks said yes (e.g. a check "
                                      "and its recheck). The answer is the contracts that meet every condition. "
                                      "Example: [[\"K1\", \"K2\"], [\"K3\"]]"}},
        "required": ["kind", "conditions"]}}
