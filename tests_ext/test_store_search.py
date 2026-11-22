import pytest

from paperparse_ext.store import HYBRID_PARAMS, hnsw_settings_sql, hybrid_search_sql, rrf_fuse


def test_rrf_fuse_order_and_scores():
    out = rrf_fuse([["a", "b", "c"], ["b", "d"]], k=60)
    assert [x[0] for x in out] == ["b", "a", "d", "c"]
    s = dict(out)
    assert s["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert s["a"] == pytest.approx(1 / 61)
    assert s["d"] == pytest.approx(1 / 62)
    assert s["c"] == pytest.approx(1 / 63)


def test_rrf_fuse_limit_and_ties():
    assert len(rrf_fuse([["a", "b", "c"], ["b", "d"]], k=60, limit=2)) == 2
    assert [x[0] for x in rrf_fuse([["z"], ["y"]])] == ["y", "z"]
    assert rrf_fuse([]) == []


def test_rrf_fuse_duplicate_counts_once():
    out = dict(rrf_fuse([["a", "b", "a"]], k=60))
    assert out["a"] == pytest.approx(1 / 61)
    assert out["b"] == pytest.approx(1 / 62)


def test_hybrid_sql_basic():
    sql = hybrid_search_sql("m")
    assert HYBRID_PARAMS == ("query_text", "query_vec", "k_lex", "k_dense", "rrf_k", "limit")
    for name in HYBRID_PARAMS:
        assert f"%({name})s" in sql
    for frag in ("chunk_embedding_m", "websearch_to_tsquery", "<=>", "FULL OUTER JOIN",
                 "'english'", "::halfvec", "ts_rank_cd"):
        assert frag in sql
    assert "%(paper_ids)s" not in sql and "c.kind = ANY" not in sql
    assert "%s" not in sql.replace("%(", "")  # only named params


def _ctes(sql):
    lex, rest = sql.split("dense_nn AS MATERIALIZED (")
    dense_nn, rest = rest.split("dense AS (")
    dense = rest.split("fused AS (")[0]
    return lex, dense_nn, dense


EXPECTED = """WITH lex AS (
  SELECT c.chunk_id,
         row_number() OVER (ORDER BY ts_rank_cd(c.tsv, q) DESC, c.chunk_id) AS rank
  FROM chunk c, websearch_to_tsquery('english', %(query_text)s) q
  WHERE c.tsv @@ q
  ORDER BY rank LIMIT %(k_lex)s),
dense_nn AS MATERIALIZED (
  SELECT e.chunk_id, e.embedding <=> %(query_vec)s::halfvec AS dist
  FROM chunk_embedding_m e JOIN chunk c ON c.chunk_id = e.chunk_id
  WHERE e.modality = 'text' AND e.text_sha256 = c.text_sha256
  ORDER BY e.embedding <=> %(query_vec)s::halfvec
  LIMIT %(k_dense)s),
dense AS (
  SELECT chunk_id, row_number() OVER (ORDER BY dist, chunk_id) AS rank
  FROM dense_nn),
fused AS (
  SELECT chunk_id,
         coalesce(1.0 / (%(rrf_k)s + lex.rank), 0) + coalesce(1.0 / (%(rrf_k)s + dense.rank), 0) AS score
  FROM lex FULL OUTER JOIN dense USING (chunk_id))
SELECT c.chunk_id, c.paper_id, c.kind, c.header, c.body, c.page_start, c.bbox,
       c.object_id, c.content_source, f.score
FROM fused f JOIN chunk c USING (chunk_id)
ORDER BY f.score DESC, c.chunk_id LIMIT %(limit)s"""


def test_hybrid_sql_exact_statement():
    assert " ".join(hybrid_search_sql("m").split()) == " ".join(EXPECTED.split())


def test_hybrid_sql_dense_ctes_hnsw_shape():
    sql = hybrid_search_sql("m")
    _, dense_nn, dense = _ctes(sql)
    assert "row_number" not in dense_nn
    assert "e.text_sha256 = c.text_sha256" in dense_nn
    assert "e.modality = 'text'" in dense_nn
    order = "ORDER BY e.embedding <=> %(query_vec)s::halfvec"
    assert order in dense_nn
    assert dense_nn.index("LIMIT %(k_dense)s") > dense_nn.index(order)
    assert "row_number() OVER (ORDER BY dist, chunk_id)" in dense
    assert "%(" not in dense
    assert sql.count("%(query_vec)s") == 2


def test_hybrid_sql_kinds():
    sql = hybrid_search_sql("m", kinds=["table", "equation"])
    lex, dense_nn, dense = _ctes(sql)
    f = "c.kind = ANY(ARRAY['table','equation'])"
    assert f in lex and f in dense_nn and f not in dense
    with pytest.raises(ValueError):
        hybrid_search_sql("m", kinds=["table", "x'); drop table chunk; --"])
    with pytest.raises(ValueError):
        hybrid_search_sql("m", kinds=["nope"])


def test_hybrid_sql_paper_ids():
    sql = hybrid_search_sql("m", paper_ids=True)
    assert sql.count("%(paper_ids)s") == 2
    lex, dense_nn, dense = _ctes(sql)
    assert lex.count("%(paper_ids)s") == 1 and dense_nn.count("%(paper_ids)s") == 1
    assert "%(paper_ids)s" not in dense


@pytest.mark.parametrize("empty", [[], ()])
def test_hybrid_sql_empty_kinds_rejected(empty):
    with pytest.raises(ValueError, match="kinds must be None or non-empty"):
        hybrid_search_sql("m", kinds=empty)


def test_hybrid_sql_never_empty_array():
    for kw in ({}, {"kinds": None}, {"kinds": ["table"]}, {"paper_ids": True},
               {"kinds": ["table", "equation"], "paper_ids": True}):
        assert "ARRAY[]" not in hybrid_search_sql("m", **kw)


def test_hnsw_settings_sql():
    assert hnsw_settings_sql(50) == ["SET LOCAL hnsw.ef_search = 50"]
    assert hnsw_settings_sql(10) == ["SET LOCAL hnsw.ef_search = 40"]
    assert hnsw_settings_sql(1000, iterative=True) == [
        "SET LOCAL hnsw.ef_search = 1000", "SET LOCAL hnsw.iterative_scan = relaxed_order"]
    for bad in (0, 1001, True, "50"):
        with pytest.raises(ValueError):
            hnsw_settings_sql(bad)


def test_hybrid_sql_bad_slug():
    with pytest.raises(ValueError):
        hybrid_search_sql("x; drop")
