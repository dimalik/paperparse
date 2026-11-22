import pytest

from paperparse_ext.store import core_ddl, embedding_ddl, embedding_table, slug_ok


def test_core_ddl_order():
    s = core_ddl()
    assert len(s) == 7
    assert s[0] == "CREATE EXTENSION IF NOT EXISTS vector"
    assert s[1].startswith("CREATE TABLE IF NOT EXISTS paper (")
    assert s[2].startswith("CREATE TABLE IF NOT EXISTS chunk (")
    assert "GENERATED ALWAYS AS (to_tsvector('english', text_embed)) STORED" in s[2]
    assert "REFERENCES paper ON DELETE CASCADE" in s[2]
    assert s[3] == "CREATE INDEX IF NOT EXISTS chunk_tsv_idx ON chunk USING gin (tsv)"
    assert s[4] == "CREATE INDEX IF NOT EXISTS chunk_paper_kind_idx ON chunk (paper_id, kind)"
    assert s[5].startswith("CREATE TABLE IF NOT EXISTS reference_edge (")
    assert "PRIMARY KEY (paper_id, ref_id)" in s[5]
    assert "cited_paper_id text REFERENCES paper ON DELETE SET NULL" in s[5]
    assert s[6].startswith("CREATE TABLE IF NOT EXISTS embedding_model (")
    assert all("IF NOT EXISTS" in x for x in s)


def test_embedding_ddl():
    s = embedding_ddl("nemotron35_embed_1b", 1024)
    assert len(s) == 2
    joined = "\n".join(s)
    assert "halfvec(1024)" in joined and "halfvec_cosine_ops" in joined
    assert s[0].startswith("CREATE TABLE IF NOT EXISTS chunk_embedding_nemotron35_embed_1b (")
    assert "USING hnsw" in s[1]
    assert "chunk_embedding_nemotron35_embed_1b_hnsw_idx" in s[1]
    assert "PRIMARY KEY (chunk_id, modality)" in s[0]


@pytest.mark.parametrize("slug", ["x; drop", "A", "", "a" * 41, "1abc", "a-b"])
def test_bad_slug(slug):
    assert not slug_ok(slug)
    with pytest.raises(ValueError):
        embedding_ddl(slug, 8)
    with pytest.raises(ValueError):
        embedding_table(slug)


def test_slug_limits():
    assert slug_ok("a" * 40) and slug_ok("m") and slug_ok("a_1")
    assert embedding_table("m") == "chunk_embedding_m"


@pytest.mark.parametrize("dim", [0, 4001, -1])
def test_bad_dim(dim):
    with pytest.raises(ValueError):
        embedding_ddl("m", dim)


def test_dim_bounds_ok():
    assert "halfvec(1)" in embedding_ddl("m", 1)[0]
    assert "halfvec(4000)" in embedding_ddl("m", 4000)[0]
