"""Checks against the built dev database; skipped if Postgres isn't running or the database isn't built
(docker compose up -d; uv run scripts/build_db.py)."""

import json
from pathlib import Path

import pandas as pd
import psycopg
import pytest
from contract_extractor.flags import SIGNALS

from contract_qa import cuad, db
from contract_qa import score as S
from contract_qa.chunks import chunk_text
from contract_qa.tools import MAX_RESULT_CHARS, ROW_LIMIT, Tools


def reachable() -> bool:
    try:
        db.reader_conn("dev").close()
        return True
    except psycopg.Error:
        return False


pytestmark = pytest.mark.skipif(not (cuad.RAW_DIR / "master_clauses.csv").exists() or not reachable(),
                                reason="dev database not available")

DEV = json.loads(Path("data/processed/split.json").read_text(encoding="utf-8"))["dev"]


@pytest.fixture(scope="module")
def conn():
    with db.reader_conn("dev") as c:
        yield c


def test_only_the_dev_corpus(conn):
    assert {r[0] for r in conn.execute("SELECT doc_id FROM contracts")} == set(DEV)
    assert conn.execute("SELECT count(DISTINCT doc_id) FROM chunks").fetchone()[0] == len(DEV)


def test_tables_and_columns_carry_no_labels(conn):
    """Only the three tables, with exactly these columns: nothing from master_clauses.csv or gold files."""
    rows = conn.execute("SELECT table_name, column_name FROM information_schema.columns "
                        "WHERE table_schema = 'public' ORDER BY table_name, ordinal_position").fetchall()
    columns: dict[str, list[str]] = {}
    for table, column in rows:
        columns.setdefault(table, []).append(column)
    assert columns == {
        "contracts": ["doc_id", "parties", "n_chars", "n_chunks"],
        "fields": ["doc_id", "field", "value", "value_text", "year", "month", "day", "perpetual", "places",
                   "bool_value", "quote", "flags", "flagged"],
        "chunks": ["chunk_id", "doc_id", "ord", "start_char", "end_char", "text", "tsv"],
    }


def test_fields_are_the_extractors_run_1(conn):
    for doc_id, value in conn.execute("SELECT doc_id, value FROM fields WHERE field = 'governing_law'"):
        extraction = json.loads((cuad.EXTRACTOR_RUN / f"{doc_id}.json").read_text(encoding="utf-8"))["extraction"]
        assert value == extraction["governing_law"]["value"]


def test_flags_match_the_extractors_signals(conn):
    """Recomputed from run 1 (disagreement from the flag files); equal to the extractor's fixed flags wherever
    those have a row."""
    mine = {(d, f): set(fl) for d, f, fl in conn.execute("SELECT doc_id, field, flags FROM fields")}
    csv = pd.concat(pd.read_csv(p) for p in sorted(cuad.EXTRACTOR_RUN.glob("review_flags_*_fixed.csv")))
    compared = 0
    for r in csv.itertuples():
        if (r.doc_id, r.field) in mine:
            want = {s for s in SIGNALS if getattr(r, s)} | ({"failed"} if r.failed else set())
            assert mine[(r.doc_id, r.field)] == want, (r.doc_id, r.field)
            compared += 1
    assert compared > 550


def test_chunks_are_the_chunker_output_and_round_trip(conn):
    paths = {c.doc_id: c.txt_path for c in cuad.load_contracts()}
    stored: dict[str, list] = {}
    for doc_id, o, s, e, text in conn.execute("SELECT doc_id, ord, start_char, end_char, text FROM chunks "
                                              "ORDER BY doc_id, ord"):
        stored.setdefault(doc_id, []).append((o, s, e, text))
    for doc_id in DEV:
        raw = cuad.read_text(paths[doc_id])
        assert stored[doc_id] == [(c.ord, c.start, c.end, c.text) for c in chunk_text(raw)]
        assert all(" ".join(raw[s:e].split()) == t for _, s, e, t in stored[doc_id])


def test_reader_cannot_write_or_reach_the_other_corpus(conn):
    tools = Tools(conn)
    for stmt in ["DELETE FROM chunks", "CREATE TEMP TABLE x (a int)", "INSERT INTO contracts VALUES ('x', '', 0, 0)"]:
        assert "error" in tools.query_contracts(stmt)
    # a data-modifying WITH passes the SELECT check; the database refuses it: read-only, and without that, no privilege
    write = "WITH x AS (INSERT INTO contracts VALUES ('x', '', 0, 0) RETURNING 1) SELECT * FROM x"
    assert "ReadOnlySqlTransaction" in tools.call("query_contracts", {"sql": write})["error"]
    conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ WRITE")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute(write)
    conn.execute("RESET ALL")
    # only the owner and this corpus's reader may connect; PUBLIC (so the other corpus's reader) has nothing
    acl = conn.execute("SELECT datacl::text[] FROM pg_database WHERE datname = %s", [db.dbname("dev")]).fetchone()[0]
    grantees = {entry.split("=")[0] for entry in acl}
    assert grantees == {db.setting("QA_PG_USER", "qa"), db.reader_role("dev")}, acl
    assert not any(entry.startswith("=") for entry in acl)  # an empty grantee is PUBLIC


def test_session_settings_do_not_outlive_a_tool_call(conn):
    """One connection serves every question of a run; RESET ALL before each call undoes a model's SET."""
    tools = Tools(conn)
    assert "error" in tools.query_contracts("SET search_path = pg_catalog")  # not a SELECT: refused
    tools.call("query_contracts", {"sql": "SELECT set_config('search_path', 'pg_catalog', false)"})
    tools.call("query_contracts", {"sql": "SELECT set_config('statement_timeout', '0', false)"})
    assert tools.call("search_clauses", {"query": "governing law", "limit": 1})["results"]
    assert tools.call("query_contracts", {"sql": "SHOW statement_timeout"})["error"]  # SHOW isn't a SELECT
    assert tools.call("query_contracts", {"sql": "SELECT current_setting('statement_timeout'), "
                                                 "current_setting('transaction_read_only')"})["rows"] == [["5s", "on"]]


def test_sql_with_percent_signs(conn):
    r = Tools(conn).call("query_contracts", {"sql": "SELECT count(*) FROM contracts WHERE doc_id ILIKE '%agreement%'"})
    assert r["rows"][0][0] > 50


def test_the_scorer_locates_every_chunk_and_excerpt(conn):
    """What the tools show the model is contract text: copied as a quote, the scorer verifies it."""
    paths = {c.doc_id: c.txt_path for c in cuad.load_contracts()}
    for doc_id, text in conn.execute("SELECT doc_id, text FROM chunks"):
        assert S.locate(text, cuad.normalized_text(paths[doc_id]))[0] == "verified", (doc_id, text[:80])
    tools, excerpts = Tools(conn), 0
    for query in ["assign consent third party", "limitation of liability", "terminate convenience notice",
                  "insurance policy", "audit books records", "exclusive", "royalty revenue share"]:
        for one in (False, True):
            for r in tools.call("search_clauses", {"query": query, "one_per_contract": one, "limit": 30})["results"]:
                assert S.locate(r["text"], cuad.normalized_text(paths[r["doc_id"]]))[0] == "verified", r
                excerpts += r["excerpt"]
    assert excerpts > 100


def test_one_search_covers_the_corpus(conn):
    r = Tools(conn).call("search_clauses", {"query": "agreement", "one_per_contract": True})  # default: every contract
    assert r["matching"] == "100 contracts" and len(r["results"]) == 100 and "cut" not in r and "more" not in r
    assert len(json.dumps(r)) <= MAX_RESULT_CHARS
    r = Tools(conn).call("search_clauses", {"query": "agreement", "one_per_contract": True, "limit": 5})
    assert len(r["results"]) == 5 and r["more"].startswith("95 more contracts")


def test_top_chunks_per_contract(conn):
    """check_contracts' retrieval: at most TOP_K full chunks per contract, in contract order, all matching the query,
    the best one being search_clauses' best for that contract; contracts without a match are absent."""
    from contract_qa.checks import TOP_K
    tools = Tools(conn)
    corpus = tools.corpus_doc_ids()
    assert len(corpus) == 100
    top = tools.top_chunks("assign consent third party", corpus)
    assert len(top) == 100 and all(1 <= len(c) <= TOP_K for c in top.values())  # "party" is in every contract
    assert 10 < len(tools.top_chunks("insurance", corpus)) < 100
    for doc_id, chunks in list(top.items())[:20]:
        assert [c["ord"] for c in chunks] == sorted(c["ord"] for c in chunks)
        best = tools.search_clauses("assign consent third party", doc_ids=[doc_id], limit=1)["results"][0]
        assert best["chunk_id"] in {c["chunk_id"] for c in chunks}
        full = conn.execute("SELECT text FROM chunks WHERE chunk_id = %s", [chunks[0]["chunk_id"]]).fetchone()[0]
        assert chunks[0]["text"] == full  # full chunks, not excerpts
    assert tools.top_chunks("zzzqqq", corpus) == {} and tools.top_chunks("...", corpus) == {}


def test_bm25_ranking_on_the_corpus(conn):
    """v5's retrieval: statistics from this corpus, chunks best first by bm25.score, ties by chunk order; a rare query
    word outranks common ones."""
    from contract_qa import bm25
    tools = Tools(conn)
    corpus = tools.corpus_doc_ids()
    ranked = tools.ranked_chunks("party agreement convenience", corpus, 8, "bm25")
    stats = tools._bm25
    assert stats["n"] == conn.execute("SELECT count(*) FROM chunks").fetchone()[0] and stats["avgdl"] > 10
    assert stats["df"]["parti"] > 0.3 * stats["n"] and 0 < stats["df"]["conveni"] < 0.02 * stats["n"]
    assert all(len(cs) <= 8 for cs in ranked.values())
    with_word = 0
    for doc_id, cs in ranked.items():
        tfs = []
        for c in cs:
            tf = dict(conn.execute("SELECT lexeme, array_length(positions, 1) FROM chunks, unnest(tsv) "
                                   "WHERE chunk_id = %s AND lexeme = ANY(%s)",
                                   [c["chunk_id"], ["parti", "agreement", "conveni"]]).fetchall())
            tfs.append((bm25.score(tf, stats["dl"][c["chunk_id"]], stats["avgdl"], stats["df"], stats["n"]),
                        c["ord"], tf))
        assert [(-sc, o) for sc, o, _ in tfs] == sorted((-sc, o) for sc, o, _ in tfs)  # best first, ties by ord
        any_has = conn.execute("SELECT count(*) FROM chunks WHERE doc_id = %s AND tsv @@ 'conveni'::tsquery",
                               [doc_id]).fetchone()[0]
        if any_has:
            with_word += 1
            assert "conveni" in tfs[0][2], doc_id  # the rare word's chunk comes first
    assert with_word > 10
    v4 = tools.top_chunks("party agreement convenience", corpus[:5])
    assert all(len(cs) <= 5 for cs in v4.values())  # the default is still v4's: ts_rank, 5


def test_quote_check_catches_the_smoke_run_failures(conn):
    """Dev smoke run 0 (dev-A01): a quote shortened with '...', and a real quote under the wrong doc_id."""
    tools = Tools(conn)
    aimmune = "AimmuneTherapeuticsInc_20200205_8-K_EX-10.3_11967170_EX-10.3_Development Agreement"
    phasebio = "PhasebioPharmaceuticalsInc_20200330_10-K_EX-10.21_12086810_EX-10.21_Development Agreement"
    quote = ("Neither Party may assign or transfer this Agreement or any rights or obligations hereunder without the "
             "prior written consent of the other Party")
    assert tools.verify_quotes([{"doc_id": aimmune, "quote": quote}]) == []
    assert tools.verify_quotes([{"doc_id": aimmune.lower(), "quote": quote.upper()}]) == []  # format only
    [wrong] = tools.verify_quotes([{"doc_id": phasebio, "quote": quote}])
    assert wrong.startswith("quote not found") and f"(it is in {aimmune!r})" in wrong
    conformis = "ConformisInc_20191101_10-Q_EX-10.6_11861402_EX-10.6_Development Agreement"
    elided = ("either Party shall be permitted, without any need for the other Party's consent, to assign this "
              "Agreement (a) in whole or in part to an Affiliate ... provided that the assigning Party provides the "
              "other Party notice of")
    [short] = tools.verify_quotes([{"doc_id": conformis, "quote": elided}])
    assert short.startswith("quote not found") and "(it is in" not in short
    assert "not a contract" in tools.verify_quotes([{"doc_id": "nope", "quote": quote}])[0]


def test_tools(conn):
    tools = Tools(conn)
    r = tools.query_contracts("SELECT doc_id FROM chunks")
    assert r["truncated"] and len(r["rows"]) == ROW_LIMIT
    r = tools.search_clauses("governed by the laws of", one_per_contract=True, limit=100, match="all")
    docs = [x["doc_id"] for x in r["results"]]
    assert len(docs) == len(set(docs)) > 50
    hit = r["results"][0]
    full = tools.get_clause(chunk_id=hit["chunk_id"], context=1)
    middle = next(c for c in full["chunks"] if c["chunk_id"] == hit["chunk_id"])
    assert hit["text"] in middle["text"] and full["doc_id"] == hit["doc_id"]
    assert tools.get_clause(doc_id=hit["doc_id"], ord=0)["chunks"][0]["ord"] == 0
    assert "error" in tools.get_clause(doc_id=hit["doc_id"], ord=10_000)
    only = tools.search_clauses("governed laws", doc_ids=[hit["doc_id"]])["results"]
    assert only and {x["doc_id"] for x in only} == {hit["doc_id"]}


def test_the_committed_fields_only_records_match_the_database(conn):
    from contract_qa import fields_only
    questions = [json.loads(x) for x in Path("data/questions/dev_v1.jsonl").read_text(encoding="utf-8").splitlines()]
    path = Path(f"data/runs/fields_only__{fields_only.VERSION}/dev_run1.jsonl")
    saved = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    now = [fields_only.record(conn, q, 1) for q in questions]
    assert [(r["qid"], r["status"], r["final"]) for r in now] == [(r["qid"], r["status"], r["final"]) for r in saved]
