import json
import os
import re
import types
import uuid

import pytest
from ext_factories import make_document

from paperparse_ext.store import (
    Chunk, apply_ddl, chunk_document, connect_from_env, core_ddl, embedding_ddl,
    hnsw_settings_sql, hybrid_search_sql, pending_embeddings_sql, register_embedding_model, store_embeddings,
    upsert_paper, vector_literal,
)
from paperparse_ext.store.cli import main as cli_main

TITLE = "A Synthetic Study of Widget Alignment"


class Boom(RuntimeError):
    pass


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def _tick(self):
        self.conn.n += 1
        if self.conn.fail_on == self.conn.n:
            raise Boom(f"injected failure on statement {self.conn.n}")

    def execute(self, sql, params=None):
        self.conn.calls.append(("execute", sql, params))
        self._tick()

    def executemany(self, sql, seq):
        self.conn.calls.append(("executemany", sql, list(seq)))
        self._tick()

    def fetchall(self):
        return list(self.conn.rows)


class FakeConn:
    def __init__(self, fail_on=None, rows=()):
        self.calls = []
        self.commits = 0
        self.rollbacks = 0
        self.n = 0
        self.fail_on = fail_on
        self.rows = list(rows)

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


@pytest.fixture
def doc():
    return make_document(hard=True)


@pytest.fixture
def cs(doc):
    return chunk_document(doc)


def _n_placeholders(sql):
    return len(re.findall(r"%s", sql))


# ---------------------------------------------------------------- apply_ddl / register

def test_apply_ddl():
    conn = FakeConn()
    apply_ddl(conn)
    assert [c[1] for c in conn.calls] == core_ddl()
    assert conn.commits == 1
    conn = FakeConn()
    apply_ddl(conn, embedding=("m", 8))
    assert [c[1] for c in conn.calls] == core_ddl() + embedding_ddl("m", 8)


def test_register_embedding_model_inserts():
    conn = FakeConn(rows=[])
    register_embedding_model(conn, "m", "tag", 8)
    assert len(conn.calls) == 2
    assert conn.calls[0][1].startswith("SELECT") and conn.calls[0][2] == ("m",)
    assert "ON CONFLICT (slug) DO NOTHING" in conn.calls[1][1]
    assert conn.calls[1][2] == ("m", "tag", 8)
    assert conn.commits == 1


def test_register_embedding_model_same_is_noop():
    conn = FakeConn(rows=[("tag", 8)])
    register_embedding_model(conn, "m", "tag", 8)
    assert len(conn.calls) == 1


@pytest.mark.parametrize("row", [("tag", 16), ("other", 8)])
def test_register_embedding_model_conflict(row):
    conn = FakeConn(rows=[row])
    with pytest.raises(ValueError):
        register_embedding_model(conn, "m", "tag", 8)
    assert len(conn.calls) == 1


def test_register_bad_slug():
    with pytest.raises(ValueError):
        register_embedding_model(FakeConn(), "x; drop", "tag", 8)


def test_apply_ddl_rollback_on_failure():
    conn = FakeConn(fail_on=3)
    with pytest.raises(Boom):
        apply_ddl(conn)
    assert conn.rollbacks == 1 and conn.commits == 0


def test_register_transaction_endings():
    conn = FakeConn(rows=[("tag", 8)])
    register_embedding_model(conn, "m", "tag", 8)
    assert (conn.commits, conn.rollbacks, len(conn.calls)) == (1, 0, 1)

    conn = FakeConn(rows=[("other", 8)])
    with pytest.raises(ValueError):
        register_embedding_model(conn, "m", "tag", 8)
    assert (conn.commits, conn.rollbacks) == (0, 1)

    conn = FakeConn(rows=[])
    register_embedding_model(conn, "m", "tag", 8)
    assert (conn.commits, conn.rollbacks, len(conn.calls)) == (1, 0, 2)

    conn = FakeConn(fail_on=1, rows=[])
    with pytest.raises(Boom):
        register_embedding_model(conn, "m", "tag", 8)
    assert (conn.commits, conn.rollbacks) == (0, 1)


@pytest.mark.parametrize("dim", [0, 4001, True, "8"])
def test_register_bad_dim_touches_nothing(dim):
    conn = FakeConn(rows=[])
    with pytest.raises(ValueError):
        register_embedding_model(conn, "m", "tag", dim)
    assert conn.calls == [] and conn.commits == 0 and conn.rollbacks == 0


# ---------------------------------------------------------------- upsert_paper

def test_upsert_paper_statement_order(cs, doc):
    conn = FakeConn()
    out = upsert_paper(conn, cs, doc.model_dump_json())
    assert out == {"chunks": 15, "edges": 2}
    assert conn.commits == 1 and conn.rollbacks == 0
    kinds = [(c[0], c[1].split(" (")[0].split(" WHERE")[0]) for c in conn.calls]
    assert kinds == [
        ("execute", "INSERT INTO paper"),
        ("execute", "DELETE FROM chunk"),
        ("executemany", "INSERT INTO chunk"),
        ("execute", "DELETE FROM reference_edge"),
        ("executemany", "INSERT INTO reference_edge"),
    ]
    paper_sql = conn.calls[0][1]
    assert "ON CONFLICT (paper_id) DO UPDATE SET" in paper_sql
    assert "ingested_at = now()" in paper_sql
    for col in ("source_sha256", "title", "authors", "abstract", "n_pages", "model_tag",
                "config_hash", "pipeline_version", "document"):
        assert f"{col} = EXCLUDED.{col}" in paper_sql
    _, del_sql, del_params = conn.calls[1]
    assert "NOT (chunk_id = ANY(%s))" in del_sql
    assert del_params[0] == cs.paper.paper_id
    assert isinstance(del_params[1], list) and del_params[1] == [c.chunk_id for c in cs.chunks]
    assert len(del_params[1]) == 15
    assert len(conn.calls[2][2]) == 15
    assert conn.calls[3][2] == (cs.paper.paper_id,)
    assert len(conn.calls[4][2]) == 2
    assert "cited_paper_id" not in conn.calls[4][1]


def test_upsert_paper_param_shapes(cs, doc):
    conn = FakeConn()
    djson = doc.model_dump_json()
    upsert_paper(conn, cs, djson)
    paper_sql, paper_params = conn.calls[0][1], conn.calls[0][2]
    assert _n_placeholders(paper_sql) == len(paper_params)
    assert json.loads(paper_params[3]) == cs.paper.authors
    assert paper_params[9] == djson
    assert "%s::jsonb" in paper_sql

    chunk_sql, chunk_rows = conn.calls[2][1], conn.calls[2][2]
    assert "tsv" not in chunk_sql
    assert "ON CONFLICT (chunk_id) DO UPDATE SET" in chunk_sql
    n = _n_placeholders(chunk_sql)
    cols = chunk_sql.split("(", 1)[1].split(")", 1)[0].split(", ")
    assert n == len(cols) == 20
    i_meta, i_sp, i_bids, i_bbox = (cols.index(c) for c in ("meta", "section_path",
                                                            "block_ids", "bbox"))
    for row, ch in zip(chunk_rows, cs.chunks, strict=True):
        assert len(row) == n
        assert isinstance(row[i_meta], str) and json.loads(row[i_meta]) == ch.meta
        assert isinstance(row[i_sp], list) and isinstance(row[i_bids], list)
        if ch.bbox is None:
            assert row[i_bbox] is None
        else:
            assert row[i_bbox] == list(ch.bbox)
    assert any(c.bbox is None for c in cs.chunks)
    for col in cols[1:]:
        assert f"{col} = EXCLUDED.{col}" in chunk_sql

    edge_sql, edge_rows = conn.calls[4][1], conn.calls[4][2]
    for row in edge_rows:
        assert len(row) == _n_placeholders(edge_sql)


def test_upsert_paper_rollback_on_chunk_failure(cs, doc):
    conn = FakeConn(fail_on=3)
    with pytest.raises(Boom):
        upsert_paper(conn, cs, doc.model_dump_json())
    assert conn.rollbacks == 1 and conn.commits == 0
    assert len(conn.calls) == 3


def test_no_data_values_in_sql(cs, doc):
    conn = FakeConn(rows=[])
    upsert_paper(conn, cs, doc.model_dump_json())
    register_embedding_model(conn, "m", "secret_tag_xyz", 8)
    store_embeddings(conn, "m", "text", [(cs.chunks[0].chunk_id, cs.chunks[0].text_sha256,
                                          [0.1] * 8)])
    sqls = [c[1] for c in conn.calls]
    sqls += [pending_embeddings_sql("m", "text"), pending_embeddings_sql("m", "image"),
             hybrid_search_sql("m"), hybrid_search_sql("m", kinds=["table"], paper_ids=True)]
    values = [TITLE, cs.paper.paper_id, cs.chunks[0].chunk_id, cs.chunks[5].chunk_id,
              cs.chunks[0].text_sha256, "secret_tag_xyz", "Ada Example"]
    for sql in sqls:
        for v in values:
            assert v not in sql


# ---------------------------------------------------------------- embeddings

def test_pending_embeddings_sql():
    img = pending_embeddings_sql("m", "image")
    txt = pending_embeddings_sql("m", "text")
    assert "needs_image_vector" in img and "needs_image_vector" not in txt
    assert "chunk_embedding_m" in txt
    assert "e.modality = 'text'" in txt and "e.modality = 'image'" in img
    assert "e.text_sha256 <> c.text_sha256" in txt
    assert txt.endswith("ORDER BY c.paper_id, c.ordinal")
    with pytest.raises(ValueError):
        pending_embeddings_sql("m", "audio")
    with pytest.raises(ValueError):
        pending_embeddings_sql("m", "text'; drop")
    with pytest.raises(ValueError):
        pending_embeddings_sql("Bad", "text")


def test_vector_literal():
    assert vector_literal([0.5, -1.0]) == "[0.5,-1.0]"
    assert vector_literal([1, 0.1]) == "[1.0,0.1]"


def test_store_embeddings():
    conn = FakeConn()
    rows = [("c1", "sha1", [0.5, -1.0]), ("c2", "sha2", (0.25, 2.0))]
    assert store_embeddings(conn, "m", "text", rows) == 2
    (_, sql, params), = conn.calls
    assert "INSERT INTO chunk_embedding_m" in sql and "%s::halfvec" in sql
    assert "ON CONFLICT (chunk_id, modality) DO UPDATE SET" in sql
    assert params == [("c1", "text", "[0.5,-1.0]", "sha1"), ("c2", "text", "[0.25,2.0]", "sha2")]
    assert conn.commits == 1
    with pytest.raises(ValueError):
        store_embeddings(FakeConn(), "m", "video", rows)


def test_store_embeddings_rollback_on_failure():
    conn = FakeConn(fail_on=1)
    with pytest.raises(Boom):
        store_embeddings(conn, "m", "text", [("c1", "sha1", [0.5, -1.0])])
    assert conn.rollbacks == 1 and conn.commits == 0


def test_connect_from_env_unset(monkeypatch):
    monkeypatch.delenv("PP_TEST_UNSET_DSN", raising=False)
    with pytest.raises(RuntimeError):
        connect_from_env("PP_TEST_UNSET_DSN")


def test_connect_from_env_no_psycopg(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *a, **kw):
        if name == "psycopg":
            raise ImportError("no psycopg")
        return real_import(name, *a, **kw)

    secret = "postgresql://user:hunter2@db/x"
    monkeypatch.setenv("PP_TEST_DSN_X", secret)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="psycopg is not installed") as ei:
        connect_from_env("PP_TEST_DSN_X")
    assert "hunter2" not in str(ei.value)


SECRET_DSN = "postgresql://user:hunter2@db/x"


def _failing_psycopg(monkeypatch):
    def connect(dsn):
        raise ConnectionError(f'connection to "{dsn}" failed')

    monkeypatch.setitem(__import__("sys").modules, "psycopg",
                        types.SimpleNamespace(connect=connect))
    monkeypatch.setenv("PP_TEST_DSN_X", SECRET_DSN)


def test_connect_from_env_failure_hides_dsn(monkeypatch):
    _failing_psycopg(monkeypatch)
    with pytest.raises(RuntimeError) as ei:
        connect_from_env("PP_TEST_DSN_X")
    msg = str(ei.value)
    assert "hunter2" not in msg
    assert "ConnectionError" in msg and "PP_TEST_DSN_X" in msg
    assert ei.value.__cause__ is None and ei.value.__suppress_context__ is True


# ---------------------------------------------------------------- CLI

def test_cli_chunks(tmp_path, doc, capsys):
    p = tmp_path / "doc.json"
    p.write_text(doc.model_dump_json(), encoding="utf-8")
    out = tmp_path / "chunks.jsonl"
    assert cli_main(["chunks", str(p), "-o", str(out)]) == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 15
    chunks = [Chunk.model_validate_json(x) for x in lines]
    assert [c.ordinal for c in chunks] == list(range(15))
    assert json.loads(capsys.readouterr().out)["chunks_passage"] >= 1


def test_cli_ddl(capsys):
    assert cli_main(["ddl"]) == 0
    out = capsys.readouterr().out
    assert out.count(";\n") == 7
    assert cli_main(["ddl", "--model-slug", "m", "--dim", "8"]) == 0
    out = capsys.readouterr().out
    assert out.count(";\n") == 9 and "halfvec(8)" in out
    assert cli_main(["ddl", "--model-slug", "Bad", "--dim", "8"]) == 2


def test_cli_load_unset_env(tmp_path, doc, capsys, monkeypatch):
    monkeypatch.delenv("PP_TEST_UNSET_DSN", raising=False)
    p = tmp_path / "doc.json"
    p.write_text(doc.model_dump_json(), encoding="utf-8")
    assert cli_main(["load", str(p), "--dsn-env", "PP_TEST_UNSET_DSN"]) == 2
    cap = capsys.readouterr()
    assert cap.out == ""
    assert cap.err.count("\n") == 1 and cap.err.startswith("error:")


def test_cli_load_never_prints_dsn(tmp_path, doc, capsys, monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *a, **kw):
        if name == "psycopg":
            raise ImportError("no psycopg")
        return real_import(name, *a, **kw)

    monkeypatch.setenv("PP_TEST_DSN_X", "postgresql://user:hunter2@db/x")
    monkeypatch.setattr(builtins, "__import__", fake_import)
    p = tmp_path / "doc.json"
    p.write_text(doc.model_dump_json(), encoding="utf-8")
    assert cli_main(["load", str(p), "--dsn-env", "PP_TEST_DSN_X"]) == 2
    cap = capsys.readouterr()
    assert "hunter2" not in cap.out + cap.err
    assert "psycopg is not installed" in cap.err


def test_cli_load_connect_failure_hides_dsn(tmp_path, doc, capsys, monkeypatch):
    _failing_psycopg(monkeypatch)
    p = tmp_path / "doc.json"
    p.write_text(doc.model_dump_json(), encoding="utf-8")
    assert cli_main(["load", str(p), "--dsn-env", "PP_TEST_DSN_X"]) == 2
    cap = capsys.readouterr()
    assert cap.out == ""
    assert cap.err.count("\n") == 1 and cap.err.startswith("error:")
    assert "hunter2" not in cap.out + cap.err


# ---------------------------------------------------------------- opt-in live test

def _live_conn():
    if not os.environ.get("PAPERPARSE_TEST_DSN"):
        pytest.skip("PAPERPARSE_TEST_DSN not set")
    pytest.importorskip("psycopg")
    return connect_from_env("PAPERPARSE_TEST_DSN")


def test_live_roundtrip(doc, cs):
    conn = _live_conn()
    schema = "pp_test_" + uuid.uuid4().hex[:12]
    try:
        with conn.cursor() as cur:
            cur.execute(f"CREATE SCHEMA {schema}")
            cur.execute(f"SET search_path TO {schema}, public")
        conn.commit()
        apply_ddl(conn, embedding=("test_m", 8))
        djson = doc.model_dump_json()

        def counts():
            with conn.cursor() as cur:
                cur.execute("SELECT count(*) FROM chunk")
                n_chunks = cur.fetchall()[0][0]
                cur.execute("SELECT count(*) FROM reference_edge")
                n_edges = cur.fetchall()[0][0]
            return n_chunks, n_edges

        assert upsert_paper(conn, cs, djson) == {"chunks": 15, "edges": 2}
        first = counts()
        assert upsert_paper(conn, cs, djson) == {"chunks": 15, "edges": 2}
        assert counts() == first == (15, 2)

        with conn.cursor() as cur:
            cur.execute(pending_embeddings_sql("test_m", "text"))
            pending = cur.fetchall()
        assert len(pending) == 15
        rows = [(cid, sha, [float((i + j) % 5) / 5 + 0.1 for j in range(8)])
                for i, (cid, _txt, sha) in enumerate(pending)]
        assert store_embeddings(conn, "test_m", "text", rows) == 15
        sql = hybrid_search_sql("test_m")
        params = {"query_text": "widget alignment", "query_vec": vector_literal(rows[0][2]),
                  "k_lex": 50, "k_dense": 50, "rrf_k": 60, "limit": 10}
        with conn.cursor() as cur:
            cur.execute(pending_embeddings_sql("test_m", "text"))
            assert cur.fetchall() == []
            for stmt in hnsw_settings_sql(50):
                cur.execute(stmt)
            cur.execute(sql, params)
            hits = cur.fetchall()
            cur.execute("SET LOCAL enable_seqscan = off")
            cur.execute("SET LOCAL enable_sort = off")
            cur.execute("EXPLAIN " + sql, params)
            plan = "\n".join(r[0] for r in cur.fetchall())
        conn.commit()
        assert hits and len(hits) <= 10
        assert "chunk_embedding_test_m_hnsw_idx" in plan

        stale_id = pending[0][0]
        with conn.cursor() as cur:
            cur.execute("UPDATE chunk SET text_sha256 = 'stale' WHERE chunk_id = %s",
                        (stale_id,))
            for stmt in hnsw_settings_sql(50):
                cur.execute(stmt)
            cur.execute(sql, {**params, "query_text": "zzzqqqxxxnomatch"})
            dense_hits = cur.fetchall()
        conn.commit()
        assert dense_hits
        assert stale_id not in [r[0] for r in dense_hits]
    finally:
        conn.rollback()
        with conn.cursor() as cur:
            cur.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        conn.commit()
        conn.close()
