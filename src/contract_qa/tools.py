"""The agent's three read tools, as plain Python over one corpus database (db.reader_conn).

- query_contracts: read-only SQL over the extracted fields and review flags.
- search_clauses: keyword search over the clause table (Postgres full text, ranked). Vector search is added later,
  after an embedding run is approved.
- get_clause: full text of a chunk, its offsets and position, and optionally its neighbours.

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


class Tools:
    def __init__(self, conn: psycopg.Connection):
        self.conn = conn
        self._texts: dict[str, str] | None = None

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

    # ---------- dispatch ----------

    def call(self, name: str, args: dict) -> dict:
        fn = {"query_contracts": self.query_contracts, "search_clauses": self.search_clauses,
              "get_clause": self.get_clause}.get(name)
        if fn is None:
            return {"error": f"unknown tool {name!r}"}
        try:
            self.conn.execute("RESET ALL")
            return cap(fn(**args))
        except (TypeError, ValueError) as e:  # wrong or missing arguments
            return {"error": f"bad arguments for {name}: {e}"}
        except psycopg.Error as e:
            return {"error": f"{type(e).__name__}: {str(e).strip()}"}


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
