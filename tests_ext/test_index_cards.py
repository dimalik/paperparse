"""PKG-20261127-178: S11 ``cards`` on a 30-paper fixture — card0 for every paper, card1 where an enrich
record exists (card0 text elsewhere), card files and vectors through a fake local endpoint, reruns that
ask nothing, verify over every file, currency with enrich. No network, no GPU."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from corpus_helpers import make_doc
from embed_helpers import FakeEndpoint, fake_embed_env
from index_helpers import FAKE_EMBED_URL, chandra, init, run, run_stage_offline
from llm_helpers import URL, FakeChat, fake_llm

from paperparse_ext.corpus.db import open_db, read_card_db
from paperparse_ext.corpus.search import search
from paperparse_ext.corpus.vecstore import VecStore
from paperparse_ext.enrich import llm
from paperparse_ext.index.stage_inventory import kept_rows
from paperparse_ext.index.layout import Layout

MODEL = "qwen3-embedding-0.6b"
N = 30
NO_ABSTRACT = 5  # this paper's parsed abstract is empty: card0 takes the arXiv one


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm, "_sleep", lambda s: None)


def _doc(i: int) -> dict:
    d = make_doc()
    for b in d["blocks"]:
        if b["role"] == "title":
            b["md"] = b["text"] = f"Widget Paper Number {i}"
        if b["role"] == "abstract":
            b["md"] = b["text"] = "" if i == NO_ABSTRACT else f"We study widget family {i % 7}. They are small."
    return d


def _meta(idx: Path) -> None:
    """``meta/arxiv-meta.jsonl`` for the kept papers (written before lex, which hashes it)."""
    from paperparse_ext.corpus.chunker import chunk_paper
    rows = []
    for r in kept_rows(Layout(idx)):
        p = chunk_paper(json.loads(Path(r["json"]).read_text()))["paper"]
        rows.append({"paper_id": p["paper_id"], "arxiv_id": r["arxiv_id"], "title": p["title"],
                     "abstract": f"ArXiv abstract of {p['title']}.", "found": True, "year": 2024,
                     "categories": ["cs.CL"], "primary_category": "cs.CL", "authors": ["A"]})
    (idx / "meta").mkdir(exist_ok=True)
    (idx / "meta" / "arxiv-meta.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")


@pytest.fixture
def idx(tmp_path):
    root = tmp_path / "parsed"
    for i in range(N):
        chandra(root, f"2405.{i + 1:05d}", sha_=f"{i + 1:016x}" + "0" * 48, doc=_doc(i))
    idx = tmp_path / "idx"
    init(idx, root, "--shard-papers", "10")
    for s in ("inventory", "bundle", "chunk"):
        rc, out, err = run_stage_offline(idx, s)
        assert rc == 0, (s, out, err)
    _meta(idx)
    rc, out, err = run_stage_offline(idx, "lex")
    assert rc == 0, (out, err)
    return idx


def _cards(idx, fake, *extra):
    with fake_embed_env(fake, idx.parent / "refvec"):
        return run("run", "cards", "--index", idx, "--model", MODEL, "--endpoint", FAKE_EMBED_URL, *extra)


def _numbered(*nums):
    pat = re.compile(r"^\[b:[^\]]+\] # Widget Paper Number (" + "|".join(map(str, nums)) + r")$", re.M)
    return lambda user: bool(pat.search(user))


def _pids(idx):
    s = open_db(idx / "corpus.sqlite")
    try:
        return [p["paper_id"] for p in s.papers_for_cards()]
    finally:
        s.close()


def test_card0_only_without_enrich_then_card1_after_it(idx):
    lex_sha = json.loads((idx / "state" / "lex.json").read_text())["shards"]["corpus.sqlite"]["sha256"]
    fake = FakeEndpoint()
    rc, out, err = _cards(idx, fake)
    assert rc == 0 and out["gate"] == "pass", (out, err)
    n = out["numbers"]
    assert n["cards"] == {"card0": N} and n["enrich"] == {"state": "absent", "profile_id": None}
    assert n["card0_arxiv_abstract_share"] == round(1 / N, 4) and n["card0_arxiv_title_share"] == 0.0
    assert n["vectors"] == {MODEL: {"card0": {"vectors": N, "embedded_now": True, "empty": 0}}}
    c = {x["name"]: x for x in out["checks"]}
    assert c["card0_coverage_id_mismatch"]["value"] == 0 and c["card_vectors_id_mismatch"]["value"] == 0
    assert "card1_coverage_id_mismatch" not in c and "enrich_records_mismatch" not in c
    f = read_card_db(idx / "cards" / "card0" / "cards.sqlite")
    assert [r["paper_id"] for r in f["rows"]] == sorted(_pids(idx)) and f["fts_rows"] == N
    assert {r["fidelity"] for r in f["rows"]} == {"parse", "parse+arxiv"}
    # corpus.sqlite is lex's file: never written here (lex stays verifiable)
    rc, v, _ = run("verify", "--index", idx, "--stage", "lex")
    assert rc == 0 and v["shards_bad"] == [] and lex_sha
    # a rerun does nothing: no request, no file rewritten
    before = {p: p.stat().st_mtime_ns for p in (idx / "cards").rglob("*") if p.is_file()}
    fake2 = FakeEndpoint()
    rc, out, _ = _cards(idx, fake2)
    assert rc == 0 and fake2.calls == [] and out["numbers"]["written_now"] == []
    assert {p: p.stat().st_mtime_ns for p in (idx / "cards").rglob("*") if p.is_file()} == before
    # enrich (two papers fail): cards are out of date with it -> redo builds card1 where records exist
    with fake_llm(FakeChat(garbage_if=_numbered(3, 17))):
        rc, eo, err = run("run", "enrich", "--index", idx, "--endpoint", URL)
    assert rc == 1 and eo["numbers"]["records"] == N - 2, err  # gate failed (2 / 30), stage done
    rc, out, _ = _cards(idx, FakeEndpoint())
    assert rc == 2 and out["error"]["code"] == "inputs_changed"
    fake3 = FakeEndpoint()
    rc, out, err = _cards(idx, fake3, "--redo")
    assert rc == 0 and out["gate"] == "pass", (out, err)
    n = out["numbers"]
    assert n["cards"] == {"card0": N, "card1": N, "card1-intext": N}
    assert n["card1_enriched"] == N - 2 and n["card1_enriched_share"] == round((N - 2) / N, 4)
    assert n["vectors"][MODEL]["card0"]["embedded_now"] is False  # card0 unchanged: its vectors kept
    assert n["vectors"][MODEL]["card1"]["embedded_now"] is True
    c = {x["name"]: x for x in out["checks"]}
    for name in ("card1_coverage_id_mismatch", "card1_enriched_id_mismatch", "card_fts_id_mismatch",
                 "enrich_records_mismatch", "enrich_table_mismatch"):
        assert c[name]["value"] == 0, name
    assert c["facet_rows"]["value"] > 0
    f1 = read_card_db(idx / "cards" / "card1" / "cards.sqlite")
    plain = [r for r in f1["rows"] if not r["fidelity"].startswith("enrich:")]
    assert len(plain) == 2  # the failed papers keep their card0 text
    # verify covers the card files and every vector file
    rc, v, _ = run("verify", "--index", idx, "--stage", "cards")
    assert rc == 0 and v["shards_bad"] == [] and v["shards_ok"] == 6
    vs = VecStore(idx / "cards" / "card1" / "qwen3-embedding-0.6b")
    meta = json.loads(vs.meta_path.read_text())
    meta["note"] = "edited"
    vs.meta_path.write_text(json.dumps(meta))
    rc, v, _ = run("verify", "--index", idx, "--stage", "cards")
    assert rc == 1 and [b["shard"] for b in v["shards_bad"]] == ["cards/card1/qwen3-embedding-0.6b"]


def test_search_reads_the_stage_output(idx):
    with fake_llm(FakeChat()):
        rc, _, err = run("run", "enrich", "--index", idx, "--endpoint", URL)
    assert rc == 0, err
    rc, out, err = _cards(idx, FakeEndpoint())
    assert rc == 0, (out, err)
    s = open_db(idx / "corpus.sqlite")
    res = search(s, "widget study", target="paper", mode="bm25", lists=["card-bm25", "chunk-bm25", "facet"], k=5)
    assert len(res["hits"]) == 5 and set(res["lists"]) == {"card-bm25", "chunk-bm25", "facet"}
    assert all(h["card"]["fidelity"].startswith("enrich:") for h in res["hits"])
    s.close()


def test_no_endpoint_is_exit_5_and_hosted_is_refused(idx, monkeypatch):
    monkeypatch.setattr("paperparse_ext.corpus.embed.serve_status", lambda profile, **k: [])
    with fake_embed_env(FakeEndpoint(), idx.parent / "refvec"):
        rc, out, _ = run("run", "cards", "--index", idx, "--model", MODEL)
    assert rc == 5 and out["error"]["code"] == "service"
    rc, out, _ = run("run", "cards", "--index", idx, "--model", "openai/text-embedding-3-small")
    assert rc == 2 and "local arms" in out["error"]["message"]


def test_without_a_model_no_vectors_and_registry(idx):
    rc, out, err = run("run", "cards", "--index", idx)
    assert rc == 0 and out["numbers"]["vectors"] == {}, err
    assert "card_vectors_id_mismatch" not in {c["name"] for c in out["checks"]}
    from paperparse_ext.index.stages import get_stage, registry
    assert "cards" in [s.name for s in registry()]
    st = get_stage("cards")
    assert st.needs == ["lex"] and st.format_versions() == {"CARDS_FORMAT": 2, "EMBED_FORMAT": 1, "VECTORS_FORMAT": 1}


def test_no_banned_strings_in_new_files():
    root = Path(__file__).resolve().parents[1]
    banned = ["0.17" + ".0", "env-" + "chandra", "chandra-" + "up.sh", "chandra-" + "down.sh", "/ho" + "me/"]
    for rel in ("src/paperparse_ext/index/stage_cards.py", "src/paperparse_ext/corpus/cards.py",
                "src/paperparse_ext/corpus/facetmatch.py", "tests_ext/cards_helpers.py",
                "tests_ext/test_corpus_cards.py", "tests_ext/test_corpus_facetmatch.py",
                "tests_ext/test_corpus_search_lists.py", "tests_ext/test_corpus_search_snapshot.py"):
        t = (root / rel).read_text()
        assert not [b for b in banned if b in t], rel


def _enriched(idx):
    with fake_llm(FakeChat()):
        rc, _, err = run("run", "enrich", "--index", idx, "--endpoint", URL)
    assert rc == 0, err
    rc, out, err = _cards(idx, FakeEndpoint())
    assert rc == 0 and out["gate"] == "pass", (out, err)
    return out


def test_a_record_edited_outside_the_stage_is_detected(idx):
    _enriched(idx)
    pid = _pids(idx)[0]
    f = next((idx / "enrich" / pid).glob("*.json"))
    rec = json.loads(f.read_text())
    rec["keywords"] = [{"term": "INJECTEDKEYWORD", "norm": "injectedkeyword", "in_text": True}]
    f.write_text(json.dumps(rec))  # profile and bundle sha unchanged: still "current" for enrich.run
    before = _snapshot(idx)
    for extra in ((), ("--redo",)):  # refused before anything is written: nothing published
        rc, out, err = _cards(idx, FakeEndpoint(), *extra)
        assert rc == 2 and "run enrich first" in out["error"]["message"] and out["error"]["groups"], (extra, err)
        assert _snapshot(idx) == before, extra
    s = open_db(idx / "corpus.sqlite")
    assert search(s, "INJECTEDKEYWORD", target="paper", lists=["card-bm25"], k=3)["hits"] == []
    s.close()


def test_an_edited_facet_table_is_detected(idx):
    import sqlite3
    _enriched(idx)
    con = sqlite3.connect(idx / "enrich.sqlite")
    con.execute("INSERT INTO facet VALUES('0000000000000000', 'task', 'x', 'x', NULL)")
    con.commit()
    con.close()
    before = _snapshot(idx)
    rc, out, _ = _cards(idx, FakeEndpoint())
    assert rc == 2 and "enrich.sqlite differs" in out["error"]["message"] and _snapshot(idx) == before


def test_stale_or_unfinished_enrich_refuses_and_leftover_card1_is_kept(idx):
    _enriched(idx)
    mp = idx / "state" / "enrich.json"
    m = json.loads(mp.read_text())
    stale = dict(m, code_sha256="0" * 64)
    mp.write_text(json.dumps(stale))
    man_before = (idx / "state" / "cards.json").read_text()
    for extra in ((), ("--redo",)):
        rc, out, _ = _cards(idx, FakeEndpoint(), *extra)
        assert rc == 2 and "run enrich first" in out["error"]["message"], extra
        assert (idx / "state" / "cards.json").read_text() == man_before, extra  # refused before --redo deletes
    assert (idx / "cards" / "card1" / "cards.sqlite").is_file()
    rc, v, _ = run("verify", "--index", idx, "--stage", "cards")
    assert rc == 0 and v["status"] == "done"
    mp.write_text(json.dumps(dict(m, status="running")))
    rc, out, _ = _cards(idx, FakeEndpoint())
    assert rc == 2 and "run enrich first" in out["error"]["message"]
    mp.unlink()  # enrich never ran (no manifest) but card1 sets exist: refused, never deleted
    rc, out, _ = _cards(idx, FakeEndpoint(), "--redo")
    assert rc == 2 and out["error"]["profiles"] == ["card1", "card1-intext"]
    assert (idx / "cards" / "card1" / "cards.sqlite").is_file() and (idx / "cards" / "card1-intext").is_dir()


def test_vector_sets_are_swept_and_a_tampered_set_is_made_again(idx):
    rc, out, err = _cards(idx, FakeEndpoint())
    assert rc == 0, err
    junk = idx / "cards" / "card0" / "some-old-model"
    junk.mkdir()
    (junk / "meta.json").write_text("{}")
    vdir = idx / "cards" / "card0" / "qwen3-embedding-0.6b"
    meta = json.loads((vdir / "meta.json").read_text())
    (vdir / "meta.json").write_text(json.dumps(dict(meta, note="edited")))
    fake = FakeEndpoint()
    rc, out, err = _cards(idx, fake)
    assert rc == 0 and out["numbers"]["vectors"][MODEL]["card0"]["embedded_now"] is True, err
    assert fake.embed_calls and not junk.exists()
    man = json.loads((idx / "state" / "cards.json").read_text())
    assert sorted(man["shards"]) == ["cards/card0/cards.sqlite", "cards/card0/qwen3-embedding-0.6b"]
    rc, v, _ = run("verify", "--index", idx, "--stage", "cards")
    assert rc == 0 and v["shards_ok"] == 2


def _snapshot(idx):
    files = sorted(p for p in (idx / "cards").rglob("*") if p.is_file()) + [idx / "state" / "cards.json"]
    return {str(p): p.read_bytes() for p in files}


def test_an_edited_card_file_is_rewritten_by_a_plain_run_and_by_redo(idx):
    import sqlite3
    _enriched(idx)
    cf = idx / "cards" / "card1" / "cards.sqlite"
    good = cf.read_bytes()
    for extra in ((), ("--redo",)):
        con = sqlite3.connect(cf)  # text and its FTS row edited, card_meta untouched
        con.execute("UPDATE card SET text = text || ' EDITEDCARD' WHERE rowid = 1")
        con.execute("DELETE FROM card_fts WHERE rowid = 1")
        con.execute("INSERT INTO card_fts(rowid, paper_id, profile, text) SELECT rowid, paper_id, profile, text "
                    "FROM card WHERE rowid = 1")
        con.commit()
        con.close()
        rc, out, err = _cards(idx, FakeEndpoint(), *extra)
        assert rc == 0 and "card1" in out["numbers"]["written_now"] and cf.read_bytes() == good, (extra, err)
        s = open_db(idx / "corpus.sqlite")
        assert search(s, "EDITEDCARD", target="paper", lists=["card-bm25"], k=3)["hits"] == []
        s.close()


def test_a_damaged_vector_set_is_made_again_by_a_plain_run_and_by_redo(idx):
    import numpy as np
    rc, out, err = _cards(idx, FakeEndpoint())
    assert rc == 0, err
    vf = idx / "cards" / "card0" / "qwen3-embedding-0.6b" / "cards.f16.npy"
    good = vf.read_bytes()
    for extra in ((), ("--redo",)):
        a = np.load(vf)
        a[0] = a[1]
        np.save(vf, a)  # meta.json untouched: only the content check sees it
        fake = FakeEndpoint()
        rc, out, err = _cards(idx, fake, *extra)
        assert rc == 0 and out["numbers"]["vectors"][MODEL]["card0"]["embedded_now"] is True, (extra, err)
        assert fake.embed_calls and vf.read_bytes() == good, extra


def test_verify_fails_for_a_failed_manifest_and_preflight_is_a_no_op_elsewhere(idx):
    from paperparse_ext.index.stages import Stage, get_stage
    rc, out, err = _cards(idx, FakeEndpoint())
    assert rc == 0, err
    mp = idx / "state" / "cards.json"
    m = json.loads(mp.read_text())
    mp.write_text(json.dumps(dict(m, status="failed", error="stage_failed: boom")))
    rc, v, _ = run("verify", "--index", idx, "--stage", "cards")
    assert rc == 1 and v["shards_bad"] == [] and v["status"] == "failed"  # files intact, but not a result
    assert Stage().preflight(Layout(idx), {}, {}) is None
    assert type(get_stage("lex")).preflight is Stage.preflight


def test_facet_ties_beyond_depth_keep_one_shared_rank_through_search(tmp_path):
    import sqlite3
    from cards_helpers import PID as P, build_corpus
    corpus = build_corpus(tmp_path, vectors=False)
    con = sqlite3.connect(corpus / "enrich.sqlite")
    for p in P.values():
        con.execute("INSERT INTO facet VALUES(?,?,?,?,NULL)", (p, "task", "foo", "Foo"))
    con.commit()
    con.close()
    s = open_db(corpus / "corpus.sqlite")
    out = search(s, "foo abstractword", target="paper", lists=["chunk-bm25", "facet"], k=5,
                 params={"list_depth": {"facet": 1}})
    assert out["lists"]["facet"] == 4 and {h["ranks"]["facet"] for h in out["hits"]} == {2.5}
    alone = search(s, "foo", target="paper", lists=["facet"], k=5)
    assert alone["hits"] == [] and "facet list is boost-only; combine with another list" in alone["degraded"]
    s.close()
