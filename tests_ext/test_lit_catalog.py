"""PKG-20261126-155: catalog schema, identity resolution, field precedence, have(), events, credentials."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from paperparse_ext.lit import config, events
from paperparse_ext.lit.catalog import SCHEMA, open_catalog
from paperparse_ext.lit.resolve import new_work_id, upsert, upsert_record

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((Path(__file__).parent / "lit_fixtures" / "identity_cases.json").read_text(encoding="utf-8"))["cases"]


@pytest.fixture()
def corpus(tmp_path):
    return tmp_path / "corpus"


@pytest.fixture()
def cat(corpus):
    c = open_catalog(config.catalog_path(corpus))
    yield c
    c.close()


def _events(corpus: Path) -> list[dict]:
    out = []
    for p in sorted(config.log_dir(corpus).glob("events-*.jsonl")):
        out += [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
    return out


def test_fixture_size_and_coverage():
    names = {c["name"] for c in CASES}
    assert len(CASES) >= 24
    for need in ("doi_letter_case", "arxiv_with_and_without_version", "arxiv_doi_then_id", "acl_doi_then_id",
                 "s2_and_openalex_share_only_doi", "preprint_and_published_by_title",
                 "title_same_year_different_first_author", "title_key_too_short", "bridge_two_works"):
        assert need in names


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_identity_cases(case, cat, corpus):
    wids = [upsert_record(cat, rec) for rec in case["records"]]
    final = [cat.get_work(w)["work_id"] for w in wids]
    got = {}
    for i, w in enumerate(final):
        got.setdefault(w, []).append(i)
    assert sorted(got.values()) == sorted(case["groups"])
    merges = [e for e in _events(corpus) if e["type"] == "identity_merge"]
    assert len(merges) == case.get("merge_events", 0)
    for e in merges:  # the merged-away id is gone from every table but still resolves
        gone = e["data"]["merged"]
        assert cat.references_to(gone) == {"work_ident": 0, "version": 0, "edge": 0}
        assert cat.get_work(gone)["work_id"] == e["data"]["kept"]
        assert cat.get_work(gone, follow=False)["merged_into"] == e["data"]["kept"]


def test_schema_tables_and_meta(cat):
    assert set(cat.counts()) == {"work", "work_ident", "version", "edge", "edge_fetch", "provider_cache",
                                 "provider_usage", "job", "quick_fts", "session"}
    assert cat.conn.execute("SELECT value FROM meta WHERE key='schema'").fetchone()[0] == SCHEMA == "paperparse-catalog/1"
    cols = {r[1] for r in cat.conn.execute("PRAGMA table_info(work)")}
    assert {"work_id", "title_norm", "first_author_norm", "abstract_source", "oa", "merged_into",
            "first_seen", "updated_at"} <= cols


def test_work_id_shape_and_collision(cat):
    wid = upsert_record(cat, {"source": "s2", "ids": {"doi": "10.1000/X"}})
    import hashlib
    assert wid == "w" + hashlib.sha256(b"doi:10.1000/x").hexdigest()[:12]
    # a new work whose seed would give the same 12 hex gets 2 more
    assert new_work_id(cat, {"doi": "10.1000/x"}, "", None) == "w" + hashlib.sha256(b"doi:10.1000/x").hexdigest()[:14]
    t = upsert_record(cat, {"source": "s2", "title": "No ids here", "year": 2020})
    assert t == "w" + hashlib.sha256(b"title:no ids here:2020").hexdigest()[:12]


def test_field_precedence(cat):
    base = {"source": "openalex", "ids": {"doi": "10.1000/p"}}
    wid = upsert_record(cat, {**base, "title": "Precedence", "year": 2020, "venue": "V", "abstract": "short one",
                              "cited_by_count": 10, "authors": ["Ada Lovelace"],
                              "oa": [{"url": "https://x/a.pdf", "license": "cc-by", "source": "openalex"}]})
    upsert_record(cat, {"source": "s2", "ids": {"doi": "10.1000/P"}, "title": "", "year": None, "venue": None,
                        "abstract": "", "cited_by_count": 3, "authors": [],
                        "oa": [{"url": "https://x/a.pdf", "license": None}, {"url": "https://y/b.pdf"}]})
    w = cat.get_work(wid)
    assert (w["title"], w["year"], w["venue"], w["authors"]) == ("Precedence", 2020, "V", ["Ada Lovelace"])
    assert w["abstract"] == "short one" and w["abstract_source"] == "openalex"  # empty never replaces
    assert w["cited_by_count"] == 10  # maximum
    assert [e["url"] for e in w["oa"]] == ["https://x/a.pdf", "https://y/b.pdf"]  # accumulate, unique by URL
    assert w["oa"][1]["source"] == "s2"
    upsert_record(cat, {"source": "s2", "ids": {"doi": "10.1000/p"}, "abstract": "a much longer abstract text",
                        "cited_by_count": 25})
    w = cat.get_work(wid)
    assert w["abstract"] == "a much longer abstract text" and w["abstract_source"] == "s2"
    assert w["cited_by_count"] == 25
    upsert_record(cat, {"source": "openalex", "ids": {"doi": "10.1000/p"}, "abstract": "shorter"})
    assert cat.get_work(wid)["abstract"] == "a much longer abstract text"


def test_merge_repoints_versions_edges_and_logs_one_event(cat, corpus):
    a = upsert_record(cat, {"source": "openalex", "ids": {"doi": "10.1000/m"}, "abstract": "abc",
                            "oa": [{"url": "https://a"}]})
    b = upsert_record(cat, {"source": "s2", "ids": {"arxiv": "2311.00001"}, "abstract": "longer abstract",
                            "cited_by_count": 7})
    other = upsert_record(cat, {"source": "s2", "ids": {"arxiv": "2311.00002"}})
    cat.add_version(b, kind="arxiv", label="v2", source_url="https://arxiv.org/abs/2311.00001v2")
    cat.add_version(a, kind="published", source_url="https://doi.org/10.1000/m")
    cat.add_edges([{"src_work": b, "dst_work": other, "source": "s2", "meta": {"is_influential": True}},
                   {"src_work": a, "dst_work": other, "source": "s2"},
                   {"src_work": other, "dst_work": b, "source": "openalex"},
                   {"src_work": a, "dst_work": b, "source": "parsed"}])
    res = upsert(cat, {"source": "openalex", "ids": {"doi": "10.1000/M", "arxiv": "2311.00001v2",
                                                     "openalex": "W9"}}, session="s1")
    assert res.status == "merged" and res.work_id == a and res.merged == (b,) and res.arxiv_version == "v2"
    res2 = upsert(cat, {"source": "s2", "ids": {"doi": "10.48550/arxiv.2311.00001"}})  # derived arxiv id
    assert res2.status == "matched" and res2.work_id == a
    assert cat.references_to(b) == {"work_ident": 0, "version": 0, "edge": 0}
    assert cat.get_work(b)["work_id"] == a
    w = cat.get_work(a)
    assert w["abstract"] == "longer abstract" and w["abstract_source"] == "s2" and w["cited_by_count"] == 7
    assert len(cat.versions(a)) == 2
    assert [n["work_id"] for n in cat.neighbours(a, "refs")] == [other]  # deduplicated, self-loop dropped
    assert [n["work_id"] for n in cat.neighbours(a, "citing")] == [other]
    assert cat.idents(a)["arxiv"] == ["2311.00001"] and cat.idents(a)["openalex"] == ["W9"]
    evs = [e for e in _events(corpus) if e["type"] == "identity_merge"]
    assert len(evs) == 1 and evs[0]["data"]["kept"] == a and evs[0]["data"]["merged"] == b
    assert evs[0]["session"] == "s1" and set(evs[0]) == {"ts", "session", "type", "components", "data"}


def test_have_ladder(cat):
    w = upsert_record(cat, {"source": "s2", "title": "Nothing known"})
    assert cat.have(w) == "nothing"
    upsert_record(cat, {"source": "s2", "title": "Nothing known", "ids": {"s2": "1" * 40}})
    w = upsert_record(cat, {"source": "s2", "ids": {"s2": "1" * 40}, "abstract": "Has an abstract."})
    assert cat.have(w) == "abstract"
    upsert_record(cat, {"source": "s2", "ids": {"s2": "1" * 40}, "oa": [{"url": "https://oa/x.pdf"}]})
    assert cat.have(w) == "pdf_known"
    a = upsert_record(cat, {"source": "s2", "ids": {"arxiv": "2312.00001"}})
    assert cat.have(a) == "pdf_known"
    cat.add_version(w, kind="published", pdf_sha256="b" * 64, fidelity="textlayer")
    assert cat.have(w) == "quick"
    cat.add_version(w, kind="published", pdf_sha256="b" * 64, fidelity="chandra")
    assert cat.have(w) == "parsed" and len(cat.versions(w)) == 1  # same PDF: updated, not duplicated
    assert cat.have("w000000000000") == "nothing"


def test_add_version_idempotent(cat):
    w = upsert_record(cat, {"source": "s2", "ids": {"doi": "10.1000/v"}})
    v1, new1 = cat.add_version(w, kind="arxiv", label="v1", source_url="u1")
    v2, new2 = cat.add_version(w, kind="arxiv", label="v1", source_url="u1")
    v3, new3 = cat.add_version(w, kind="arxiv", label="v2", source_url="u2")
    assert (new1, new2, new3) == (True, False, True) and v1 == v2 != v3


def test_events_append(tmp_path):
    ev = events.append(tmp_path, "search", {"q": "x"}, session="s", components={"ranker": "rrf"})
    p = events.log_path(tmp_path)
    assert re.fullmatch(r"events-\d{4}-\d{2}\.jsonl", p.name) and p.parent == tmp_path / "log"
    events.append(tmp_path, "stop", {})
    lines = p.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and json.loads(lines[0]) == ev
    assert json.loads(lines[1])["session"] is None and ev["ts"].endswith("Z")


FAKE_S2, FAKE_OA, FAKE_MAIL = "s2-secret-AAAA1111", "oa-secret-BBBB2222", "secret.person@example.invalid"


def test_credentials_env_file_and_environment(tmp_path, monkeypatch):
    for n in ("S2_API_KEY", "SEMANTIC_SCHOLAR_API_KEY", "OPENALEX_API_KEY", "UNPAYWALL_EMAIL"):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("PAPERPARSE_LIT_ENV", str(tmp_path / "missing.env"))
    assert config.credentials() == {}  # missing file is not an error
    f = tmp_path / "literature.env"
    f.write_text(f"# comment\nS2_API_KEY={FAKE_S2}\nexport OPENALEX_API_KEY=\"{FAKE_OA}\"\nOTHER=x\n", encoding="utf-8")
    monkeypatch.setenv("PAPERPARSE_LIT_ENV", str(f))
    c = config.credentials()
    assert c == {"S2_API_KEY": FAKE_S2, "OPENALEX_API_KEY": FAKE_OA}
    monkeypatch.setenv("UNPAYWALL_EMAIL", FAKE_MAIL)
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "from-env-alias")
    c = config.credentials()
    assert c["UNPAYWALL_EMAIL"] == FAKE_MAIL and c["S2_API_KEY"] == "from-env-alias"  # environment first
    monkeypatch.setenv("S2_API_KEY", "from-env")
    assert config.credentials()["S2_API_KEY"] == "from-env"
    for text in (repr(c), str(c), f"{c}", repr([c])):
        for v in (FAKE_S2, FAKE_OA, FAKE_MAIL, "from-env-alias"):
            assert v not in text
    assert "S2_API_KEY" in repr(c) and c.present() == {"S2_API_KEY": True, "OPENALEX_API_KEY": True,
                                                       "UNPAYWALL_EMAIL": True}


_SQL = re.compile(r"\b(SELECT|INSERT|UPDATE|DELETE|CREATE\s+TABLE|PRAGMA)\b|\bsqlite3\b")


def test_sql_only_in_catalog_and_scope():
    lit = ROOT / "src" / "paperparse_ext" / "lit"
    for p in sorted(lit.glob("*.py")):
        if p.name != "catalog.py":
            assert not _SQL.search(p.read_text(encoding="utf-8")), p.name
