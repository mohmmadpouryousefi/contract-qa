"""Postgres storage for the agent: extracted fields, review flags and the clause table, one database per corpus.

Each corpus (contract_qa_dev, contract_qa_test) is its own database with its own read-only role (qa_reader_dev,
qa_reader_test), so the agent of one corpus can't see the other: CONNECT is granted to that role only, and the role
has nothing but SELECT, whatever SQL the model writes.

Built from the contract texts and the extractor's v2 run-1 extractions only. CUAD labels (master_clauses.csv
answers and clause snippets) and gold files never go in. Of the extractor's review-flag files only the signal
columns are read, never gold, pred, outcome or error.

Connection settings come from the environment (.env): QA_PG_HOST, QA_PG_PORT, QA_PG_USER, QA_PG_PASSWORD (owner,
builds) and QA_PG_READER_PASSWORD (the agent's role). Defaults match docker-compose.yml.
"""

import json
import os
from pathlib import Path

import pandas as pd
import psycopg
from contract_extractor.evaluate import law_places
from contract_extractor.flags import SIGNALS, flag_contract
from contract_extractor.verify import normalize
from psycopg import sql
from psycopg.types.json import Jsonb

from contract_qa.chunks import chunk_text
from contract_qa.cuad import EXTRACTOR_RUN, read_text

CORPORA = ("dev", "test")
FIELDS = ["parties", "agreement_date", "effective_date", "expiration_date", "governing_law",
          "termination_for_convenience"]
FLAG_COLUMNS = ["doc_id", "field", "disagreement"]  # the only columns read from the extractor's flag files
STATEMENT_TIMEOUT = "5s"


def setting(name: str, default: str) -> str:
    return os.environ.get(name, default)


def dbname(corpus: str) -> str:
    if corpus not in CORPORA:
        raise ValueError(f"unknown corpus {corpus!r}")
    return f"contract_qa_{corpus}"


def reader_role(corpus: str) -> str:
    dbname(corpus)  # validates the corpus name
    return f"qa_reader_{corpus}"


def conninfo(database: str, user: str, password: str) -> str:
    return psycopg.conninfo.make_conninfo(host=setting("QA_PG_HOST", "127.0.0.1"),
                                          port=setting("QA_PG_PORT", "5433"), dbname=database, user=user,
                                          password=password)


def owner_conn(database: str = "postgres") -> psycopg.Connection:
    return psycopg.connect(conninfo(database, setting("QA_PG_USER", "qa"), setting("QA_PG_PASSWORD", "qa")),
                           autocommit=True)


def reader_conn(corpus: str) -> psycopg.Connection:
    """The agent's connection: a role with SELECT only, read-only transactions, a statement timeout."""
    conn = psycopg.connect(conninfo(dbname(corpus), reader_role(corpus),
                                    setting("QA_PG_READER_PASSWORD", "reader")), autocommit=True)
    conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
    conn.execute(sql.SQL("SET statement_timeout = {}").format(sql.Literal(STATEMENT_TIMEOUT)))
    return conn


SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;  -- embeddings are added with vector search

CREATE TABLE contracts (
    doc_id   text PRIMARY KEY,           -- CUAD file name; contains the document type
    parties  text NOT NULL,              -- extracted party names and aliases, '; '-joined (may contain errors)
    n_chars  integer NOT NULL,
    n_chunks integer NOT NULL
);

CREATE TABLE fields (
    doc_id     text NOT NULL REFERENCES contracts,
    field      text NOT NULL,            -- parties, agreement_date, effective_date, expiration_date,
                                         -- governing_law, termination_for_convenience
    value      jsonb,                    -- the extracted value as JSON; NULL if the contract doesn't state it
    value_text text,                     -- readable form: 'New York', '2019-10-01', '2019-10', 'perpetual', 'true'
    year       integer,                  -- dates: the parts the contract gives
    month      integer,
    day        integer,
    perpetual  boolean,                  -- expiration_date: no fixed end date
    places     text[],                   -- governing_law: lower-case places, e.g. {new york}
    bool_value boolean,                  -- termination_for_convenience
    quote      text,                     -- the extractor's supporting quote
    flags      text[] NOT NULL,          -- review signals that fired; check flagged fields against the clause
    flagged    boolean NOT NULL,
    PRIMARY KEY (doc_id, field)
);

CREATE TABLE chunks (
    chunk_id   integer PRIMARY KEY,
    doc_id     text NOT NULL REFERENCES contracts,
    ord        integer NOT NULL,         -- position in the contract, from 0
    start_char integer NOT NULL,         -- raw character offsets in the contract text
    end_char   integer NOT NULL,
    text       text NOT NULL,
    tsv        tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    UNIQUE (doc_id, ord)
);
CREATE INDEX chunks_tsv ON chunks USING gin (tsv);
"""


# ---------- rows ----------

def date_text(v: dict) -> str:
    """'2019-10-01', '2019-10' or '2019': the parts the contract gives."""
    parts = [f"{v['year']:04d}"]
    for p in ("month", "day"):
        if v.get(p) is None:
            break
        parts.append(f"{v[p]:02d}")
    return "-".join(parts)


def field_row(doc_id: str, field: str, value, quote: str | None, flags: list[str]) -> dict:
    row = {"doc_id": doc_id, "field": field, "value": None if value is None else Jsonb(value), "value_text": None,
           "year": None, "month": None, "day": None, "perpetual": None, "places": None, "bool_value": None,
           "quote": quote, "flags": flags, "flagged": bool(flags)}
    if value is None:
        return row
    if field == "parties":
        row["value_text"] = "; ".join(p["name"] + (f" ({p['alias']})" if p.get("alias") else "") for p in value)
    elif field.endswith("_date"):
        if value == "perpetual":
            row.update(value_text="perpetual", perpetual=True)
        else:
            row.update(value_text=date_text(value), year=value["year"], month=value.get("month"),
                       day=value.get("day"), perpetual=False if field == "expiration_date" else None)
    elif field == "governing_law":
        row.update(value_text=value, places=sorted(law_places(value)))
    elif field == "termination_for_convenience":
        row.update(value_text=str(value).lower(), bool_value=value)
    return row


def load_disagreement(run_dir: Path = EXTRACTOR_RUN) -> dict[tuple[str, str], bool]:
    """(doc_id, field) -> the 3-run disagreement signal, from the extractor's fixed flag files (signal columns only;
    it needs runs 2 and 3, which aren't downloaded). Other signals are recomputed from run 1."""
    frames = [pd.read_csv(p, usecols=FLAG_COLUMNS) for p in sorted(run_dir.glob("review_flags_*_fixed.csv"))]
    df = pd.concat(frames)
    return {(r.doc_id, r.field): bool(r.disagreement) for r in df.itertuples()}


def contract_rows(doc_id: str, txt_path: Path, disagreement: dict, run_dir: Path = EXTRACTOR_RUN):
    """(contract row, field rows, chunk rows) for one contract."""
    raw = read_text(txt_path)
    record = json.loads((run_dir / f"{doc_id}.json").read_text(encoding="utf-8"))
    extraction = record["extraction"] if record.get("status") == "ok" else None
    signals = flag_contract(FIELDS, [extraction], raw, normalize(raw))  # run 1 only: no gold, as in production
    fields = []
    for sig in signals:
        f = sig["field"]
        fired = ["failed"] if sig["failed"] else [s for s in SIGNALS if s != "disagreement" and sig[s]]
        if disagreement.get((doc_id, f)):
            fired.append("disagreement")
        item = (extraction or {}).get(f) or {}
        fields.append(field_row(doc_id, f, item.get("value"), item.get("quote"), fired))
    chunks = chunk_text(raw)
    parties = next(r["value_text"] for r in fields if r["field"] == "parties") or ""
    contract = {"doc_id": doc_id, "parties": parties, "n_chars": len(raw), "n_chunks": len(chunks)}
    return contract, fields, chunks


# ---------- build ----------

def create_database(corpus: str) -> None:
    name, role = dbname(corpus), reader_role(corpus)
    with owner_conn() as conn:
        conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", [role]).fetchone()
        password = sql.Literal(setting("QA_PG_READER_PASSWORD", "reader"))
        verb = "ALTER" if exists else "CREATE"
        conn.execute(sql.SQL(verb + " ROLE {} LOGIN PASSWORD {} NOSUPERUSER NOCREATEDB NOCREATEROLE")
                     .format(sql.Identifier(role), password))
        conn.execute(sql.SQL("ALTER ROLE {} SET default_transaction_read_only = on").format(sql.Identifier(role)))
        conn.execute(sql.SQL("ALTER ROLE {} SET statement_timeout = {}")
                     .format(sql.Identifier(role), sql.Literal(STATEMENT_TIMEOUT)))
        # no CONNECT or TEMP for anyone else, so the other corpus's reader can't get in
        conn.execute(sql.SQL("REVOKE ALL ON DATABASE {} FROM PUBLIC").format(sql.Identifier(name)))
        conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(name), sql.Identifier(role)))


def build(corpus: str, doc_ids: list[str], txt_paths: dict[str, Path], run_dir: Path = EXTRACTOR_RUN) -> dict:
    """Drop and rebuild the corpus database. Returns row counts."""
    create_database(corpus)
    disagreement = load_disagreement(run_dir)
    role = sql.Identifier(reader_role(corpus))
    counts = {"contracts": 0, "fields": 0, "chunks": 0}
    with owner_conn(dbname(corpus)) as conn:
        conn.execute(SCHEMA)
        chunk_id = 0
        with conn.transaction(), conn.cursor() as cur:
            for doc_id in sorted(doc_ids):
                contract, fields, chunks = contract_rows(doc_id, txt_paths[doc_id], disagreement, run_dir)
                cur.execute("INSERT INTO contracts VALUES (%(doc_id)s, %(parties)s, %(n_chars)s, %(n_chunks)s)",
                            contract)
                cur.executemany(
                    "INSERT INTO fields VALUES (%(doc_id)s, %(field)s, %(value)s, %(value_text)s, %(year)s, %(month)s,"
                    " %(day)s, %(perpetual)s, %(places)s, %(bool_value)s, %(quote)s, %(flags)s, %(flagged)s)", fields)
                cur.executemany("INSERT INTO chunks (chunk_id, doc_id, ord, start_char, end_char, text)"
                                " VALUES (%s, %s, %s, %s, %s, %s)",
                                [(chunk_id + c.ord, doc_id, c.ord, c.start, c.end, c.text) for c in chunks])
                chunk_id += len(chunks)
                counts["contracts"] += 1
                counts["fields"] += len(fields)
                counts["chunks"] += len(chunks)
        conn.execute(sql.SQL("REVOKE CREATE ON SCHEMA public FROM PUBLIC"))
        conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(role))
        conn.execute(sql.SQL("GRANT SELECT ON contracts, fields, chunks TO {}").format(role))
        conn.execute("ANALYZE")
    return counts
