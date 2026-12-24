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
from psycopg import sql as pgsql

ROW_LIMIT = 200
SEARCH_LIMIT = 30           # results per call; one_per_contract allows up to MAX_CONTRACT_RESULTS
MAX_CONTRACT_RESULTS = 100
SNIPPET_CHARS = 400
MAX_CONTEXT = 3
MAX_RESULT_CHARS = 40_000   # about 10k tokens; one_per_contract over 100 contracts fits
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

    def search_clauses(self, query: str, doc_ids: list[str] | None = None, limit: int = 10,
                       one_per_contract: bool = False, match: str = "any") -> dict:
        """Keyword search over the clause chunks, best first.

        match="any": chunks with any of the words, ranked by how many and how often (stemmed, stop words dropped).
        match="all": web-search syntax: every word, "quoted phrases", -excluded words.
        one_per_contract: only each contract's best chunk, so one call can cover the whole corpus."""
        cap = MAX_CONTRACT_RESULTS if one_per_contract else SEARCH_LIMIT
        limit = max(1, min(int(limit), cap))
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
        inner = pgsql.SQL(
            "SELECT chunk_id, doc_id, ord, text, ts_rank(tsv, query, 1) AS score FROM chunks, {tsquery} query "
            "WHERE {where}").format(tsquery=tsquery, where=where)
        if one_per_contract:
            stmt = pgsql.SQL("SELECT * FROM (SELECT DISTINCT ON (doc_id) * FROM ({inner}) r "
                                   "ORDER BY doc_id, score DESC, ord) b ORDER BY score DESC, doc_id LIMIT %(limit)s"
                                   ).format(inner=inner)
        else:
            stmt = pgsql.SQL("{inner} ORDER BY score DESC, doc_id, ord LIMIT %(limit)s").format(inner=inner)
        try:
            rows = self.conn.execute(stmt, {"q": q, "docs": doc_ids, "limit": limit}).fetchall()
        except psycopg.Error as e:
            return {"error": f"{type(e).__name__}: {str(e).strip()}"}
        results = [{"chunk_id": cid, "doc_id": doc, "ord": o, "score": round(float(s), 4), "text": snippet(t),
                    "truncated": len(t) > SNIPPET_CHARS} for cid, doc, o, t, s in rows]
        return {"results": results,
                "note": f"texts are cut at {SNIPPET_CHARS} characters; get_clause gives the full text"}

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


def snippet(text: str) -> str:
    """The start of a chunk, cut at a word boundary; only characters of the contract text (it may be quoted)."""
    if len(text) <= SNIPPET_CHARS:
        return text
    cut = text.rfind(" ", 0, SNIPPET_CHARS + 1)
    return text[:cut if cut > 0 else SNIPPET_CHARS]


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
                    "chunks with chunk_id, doc_id, position (ord) and the start of their text.",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string", "description": "Words to look for, e.g. 'limitation of liability'"},
         "doc_ids": {"type": "array", "items": {"type": "string"},
                     "description": "Search only these contracts (optional)"},
         "limit": {"type": "integer", "description": f"Number of results (default 10, at most {SEARCH_LIMIT}; "
                                                     f"with one_per_contract at most {MAX_CONTRACT_RESULTS})"},
         "one_per_contract": {"type": "boolean",
                              "description": "Return only each contract's best chunk, to cover many contracts"},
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
