"""PKG-20261127-184: the ``release`` stage, ``release.json``, tiers, text tars, ``verify-release``, ``defaults set``,
the sweeps refusal, ``init --sample-of`` and the identity follow-up (dropped papers' catalog versions)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from index_helpers import run
from release_helpers import copy, make_index, release, shared

from paperparse_ext.index import release as R
from paperparse_ext.index.layout import write_json_atomic


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    return shared(tmp_path_factory, "sample")


def _eligible(idx: Path) -> set:
    out = set()
    for d, dirs, files in os.walk(idx):
        for f in files:
            rel = (Path(d) / f).relative_to(idx).as_posix()
            if R.tier_of(rel, set(p.name for p in (idx / "papers").iterdir())) is not None:
                out.add(rel)
    return out


def test_every_file_once_with_its_tier_and_kind(sample):
    rel = release(sample)
    assert rel["schema"] == "paperparse-release/1" and rel["kind"] == "sample" and rel["sample_of"] is None
    paths = [e["path"] for e in rel["files"]]
    assert len(paths) == len(set(paths))
    plain = {e["path"] for e in rel["files"] if e.get("kind") != "tree"}
    assert plain == _eligible(sample)
    tier = {e["path"]: e["tier"] for e in rel["files"]}
    slug = {e["path"]: e.get("slug") for e in rel["files"]}
    assert tier["index.json"] == tier["catalog.sqlite"] == tier["meta/arxiv-meta.jsonl"] == "T1"
    assert tier["cards/card0/cards.sqlite"] == "T1" and tier["state/lex.json"] == "T1"
    assert tier["corpus.sqlite"] == "T2"
    for p in ("vectors/qwen3-embedding-0.6b/rowmap.npz", "ann/qwen3-embedding-0.6b/meta.json",
              "vectors/qwen3-embedding-0.6b/meta.json"):
        assert tier[p] == "T3" and slug[p] == "qwen3-embedding-0.6b", p
    assert tier["text/shard-0000.tar"] == "T4" and any(p.startswith("chunks/") and tier[p] == "T4" for p in tier)
    assert tier["reports/lex.json"] == "R0"
    assert not any(p.startswith(("papers/", "run/", "state/release", "logs/release")) or p == "release.json"
                   for p in paths)
    assert rel["default_pull"] == ["T1", "T2", "T3", "T4"] and rel["tiers"]["T2"]["default"]
    assert "sample" in rel["statistics_note"]
    assert (sample / "release-files-sample.txt").read_text().splitlines()[0] == "release.json"
    assert R.release_sha256(rel) == rel["release_sha256"]


def test_two_runs_same_release_sha256_and_byte_identical_tars(sample, tmp_path):
    idx = copy(sample, tmp_path / "idx")
    before = release(idx)
    tar = (idx / "text" / "shard-0000.tar").read_bytes()
    rc, out, err = run("run", "release", "--index", idx, "--allow-incomplete-sweeps", "--redo")
    assert rc == 0, err[-2000:]
    after = release(idx)
    assert after["release_sha256"] == before["release_sha256"] and after["created"] >= before["created"]
    assert (idx / "text" / "shard-0000.tar").read_bytes() == tar
    import tarfile
    with tarfile.open(idx / "text" / "shard-0000.tar") as t:
        ms = t.getmembers()
    assert [m.name for m in ms] == sorted(m.name for m in ms) and all(m.mtime == 0 for m in ms)
    assert {m.name.split("/")[-1] for m in ms} == {"paper.json", "paper.md", "manifest.json"}


def test_verify_names_a_flipped_byte(sample, tmp_path):
    idx = copy(sample, tmp_path / "idx")
    rc, out, _ = run("verify-release", "--index", idx)
    assert rc == 0 and out["ok"] and out["checked"] == len(release(idx)["files"])
    p = idx / "vectors" / "qwen3-embedding-0.6b" / "rowmap.npz"
    b = bytearray(p.read_bytes())
    b[len(b) // 2] ^= 1
    p.write_bytes(bytes(b))
    rc, out, err = run("verify-release", "--index", idx)
    assert rc == 1 and [x["path"] for x in out["bad"]] == ["vectors/qwen3-embedding-0.6b/rowmap.npz"]
    assert "vectors/qwen3-embedding-0.6b/rowmap.npz" in err
    rc, out, _ = run("verify-release", "--index", idx, "--quick")  # sizes only: a flipped byte is not seen
    assert rc == 0


def test_mutable_files_are_notes_not_failures(sample, tmp_path):
    idx = copy(sample, tmp_path / "idx")
    m = json.loads((idx / "state" / "lex.json").read_text())
    m["note"] = "rewritten by regress --update"
    (idx / "state" / "lex.json").write_text(json.dumps(m))
    rc, out, _ = run("verify-release", "--index", idx)
    assert rc == 0 and out["notes"][0]["path"] == "state/lex.json"
    rep = idx / "reports" / "lex.md"  # R0 (wall-clock values): not part of the hash, a change is a note
    rep.write_text(rep.read_text() + "edited\n")
    rc, out, _ = run("verify-release", "--index", idx)
    assert rc == 0 and {n["path"] for n in out["notes"]} == {"state/lex.json", "reports/lex.md"}
    rel = release(idx)
    body = R.release_sha256({**rel, "files": [e for e in rel["files"] if e["tier"] != "R0"]})
    assert body == rel["release_sha256"]  # R0 entries do not enter the hash


def test_defaults_set_keeps_release_sha256(sample, tmp_path):
    idx = copy(sample, tmp_path / "idx")
    sha = release(idx)["release_sha256"]
    rc, out, _ = run("defaults", "set", "rerank.pool", "50", "--index", idx)
    assert rc == 0 and out["to"] == 50
    rc, out, _ = run("defaults", "set", "card_profile", "card0", "--index", idx)
    rel = release(idx)
    assert rel["release_sha256"] == sha and rel["defaults"]["rerank"] == {"pool": 50}
    assert rel["defaults"]["card_profile"] == "card0" and rel["defaults_edited_at"]
    assert rel["defaults_released"]["rerank"] is None and len(rel["defaults_edits"]) == 2
    rc, out, _ = run("verify-release", "--index", idx)
    assert rc == 0 and out["release_sha256_ok"]
    rc, out, _ = run("defaults", "set", "bad key!", "1", "--index", idx)
    assert rc == 2


def test_tier_rules():
    pids = {"aaaa000000000000"}
    assert R.tier_of(".lock") is None and R.tier_of("x/.y.tmp-12") is None
    assert R.tier_of("papers/aaaa000000000000/paper.json", pids) is None
    assert R.tier_of("enrich/aaaa000000000000/meta-v1.json", pids) is None  # packed in enrich tars
    assert R.tier_of("enrich/shard-0000.tar", pids) == ("T4", None)
    assert R.tier_of("enrich/profile.json", pids) == ("T4", None)
    assert R.tier_of("bench/sets/cache/x.parquet") is None and R.tier_of("bench/regress/last/run.jsonl") is None
    assert R.tier_of("bench/regress/baseline.json") == ("T1", None)
    assert R.tier_of("bench/sets/manifest.json") == ("T1", None)
    assert R.tier_of("bench/sets/qs-k.jsonl") == ("B", None)
    assert R.tier_of("corpus.porter.sqlite") == ("T2", None) and R.tier_of("corpus.sqlite-wal") == ("T2", None)
    assert R.tier_of("corpus.sqlite-shm") is None and R.tier_of("catalog.sqlite-wal") == ("T1", None)
    assert R.tier_of("ann/qwen3-embedding-0.6b~hdr_ctx/hnsw/k1/index.faiss") == ("T3", "qwen3-embedding-0.6b~hdr_ctx")
    assert R.tier_of("chunks.small/shard-0000.jsonl.gz") == ("T4", None)
    assert R.tier_of("reports-full.tar.gz") is None and R.tier_of("release-files-sample.txt") is None
    assert R.tier_of("sessions/abc/find.json") is None and R.tier_of("whatever.bin") == ("X", None)


def test_refused_while_sweeps_not_final_then_allowed(sample, tmp_path):
    idx = copy(sample, tmp_path / "idx")
    rc, out, _ = run("run", "release", "--index", idx, "--redo")
    assert rc == 2 and out["error"]["code"] == "sweeps_not_final" and out["error"]["sweeps_status"] == "absent"
    st = idx / "bench" / "sweeps" / "state.json"
    write_json_atomic(st, {"sweeps": {"S-B1": {"status": "adopted"}, "S-R": {"status": "pending"}},
                           "adopted": {"values": {}, "params": {"rrf_k": 30}}})
    rc, out, _ = run("run", "release", "--index", idx, "--redo")
    assert rc == 2 and "S-R" in out["error"]["message"]
    assert (idx / "release.json").is_file()  # a refused run leaves the previous release in place
    write_json_atomic(st, {"sweeps": {"S-B1": {"status": "adopted"}, "S-R": {"status": "default kept"}},
                           "adopted": {"values": {}, "params": {"rrf_k": 30}}})
    rc, out, err = run("run", "release", "--index", idx, "--redo")
    assert rc == 0, err[-2000:]
    d = release(idx)["defaults"]
    assert d["params"] == {"rrf_k": 30} and d["source"]["params"] == "sweeps state" and d["source"]["sweeps_status"] == "final"


def _layers(root, *, full=None, chosen=None, adopted=None, sweeps=None):
    if chosen is not None:
        write_json_atomic(root / "reports" / "bench.json", {"numbers": {"chosen": chosen}})
    if adopted is not None:
        write_json_atomic(root / "bench" / "regress" / "variants.json", {"variants": [{"name": "adopted", **adopted}]})
    if sweeps is not None:
        write_json_atomic(root / "bench" / "sweeps" / "state.json", {"sweeps": {"S-E": {"status": "adopted"}},
                                                                     "adopted": sweeps})
    return {"sample_of": {"build_id": "full", "defaults": full}} if full is not None else {}


FULL = {"embedder": "qwen3-embedding-8b", "vector_form": {"dims": 512, "dtype": "float16"}, "text_form": "hdr_ctx",
        "first_stage": "binary", "lists": {"paper": ["chunk-bm25", "facet"]}, "card_profile": "card0",
        "rerank": {"model": "qwen3-reranker-8b", "pool": 100}, "results": "rows", "params": {"rrf_k": 10}}
CHOSEN = {"arm": "qwen3-embedding-4b", "text_form": "hdr_llm", "first_stage": "exact", "card_profile": "card1",
          "lists": ["chunk-bm25", "chunk-dense", "card-bm25", "row-bm25"], "rerank": "rerank-qwen3-reranker-4b@50",
          "results": "tuples"}
ADOPTED = {"embedder": "qwen3-embedding-0.6b", "vector_form": {"dims": 256, "dtype": "float16"}, "text_form": "hdr",
           "first_stage": "hnsw", "lists": ["chunk-bm25", "chunk-dense"], "card_profile": "card0",
           "params": {"rrf_k": 30}}
SWEEPS = {"values": {"embedder": "qwen3-embedding-4b", "dims": 1024, "precision": "int8", "text_form": "hdr_llm",
                     "ann.type": "ivfpq", "lists.facet": True, "lists.chunk-dense": False, "card_profile": "card1",
                     "rerank_model": "qwen3-reranker-0.6b", "rerank_pool": 20},
          "params": {"fusion": "wrrf"}}


def test_defaults_precedence_one_rule_for_every_field(tmp_path):
    """Ruling (review item 8): full release < bench chosen < regress adopted < sweeps, field by field."""
    root = tmp_path / "idx"
    d = R.release_defaults(root, _layers(root, full=FULL))  # a sample of a full release: its defaults are the base
    assert {k: d[k] for k in ("embedder", "first_stage", "card_profile", "results", "params")} == {
        "embedder": "qwen3-embedding-8b", "first_stage": "binary", "card_profile": "card0", "results": "rows",
        "params": {"rrf_k": 10}}
    assert d["rerank"] == {"model": "qwen3-reranker-8b", "pool": 100} and d["source"]["embedder"] == "full release"
    cfg = _layers(root, full=FULL, chosen=CHOSEN)
    d = R.release_defaults(root, cfg)
    assert d["embedder"] == "qwen3-embedding-4b" and d["first_stage"] == "flat" and d["text_form"] == "hdr_llm"
    assert d["vector_form"] == FULL["vector_form"] and d["source"]["vector_form"] == "full release"
    assert d["rerank"] == {"model": "qwen3-reranker-4b", "pool": 50} and d["source"]["rerank"] == "bench"
    assert d["lists"]["table"][-1] == "row-bm25" and d["params"] == {"rrf_k": 10}
    assert d["results"] == "rows" and "results stage" in d["results_note"]  # tuples chosen, results stage not passed
    write_json_atomic(root / "state" / "results.json", {"status": "done", "gate": "pass"})
    assert R.release_defaults(root, cfg)["results"] == "tuples"
    cfg = _layers(root, full=FULL, chosen=CHOSEN, adopted=ADOPTED)
    d = R.release_defaults(root, cfg)
    assert (d["embedder"], d["first_stage"], d["card_profile"], d["text_form"]) == ("qwen3-embedding-0.6b", "hnsw",
                                                                                     "card0", "hdr")
    assert d["vector_form"] == {"dims": 256, "dtype": "float16"} and d["params"] == {"rrf_k": 30}
    assert d["lists"]["paper"] == ["chunk-bm25", "chunk-dense"] and d["source"]["lists"] == "regress adopted"
    assert d["rerank"]["model"] == "qwen3-reranker-4b"  # the pack has no rerank: bench stands
    cfg = _layers(root, full=FULL, chosen=CHOSEN, adopted=ADOPTED, sweeps=SWEEPS)
    d = R.release_defaults(root, cfg)
    assert (d["embedder"], d["first_stage"], d["card_profile"], d["text_form"]) == ("qwen3-embedding-4b", "ivfpq",
                                                                                     "card1", "hdr_llm")
    assert d["vector_form"] == {"dims": 1024, "dtype": "int8"} and d["params"] == {"fusion": "wrrf"}
    assert d["lists"]["paper"] == ["chunk-bm25", "facet"] and d["rerank"] == {"model": "qwen3-reranker-0.6b",
                                                                              "pool": 20}
    assert set(d["source"].values()) == {"sweeps state", "bench"}  # results stays with bench
    # consent: never enabled by a release; the registry's fallbacks are candidates only
    assert d["hosted_fallback"] is None and d["hosted_fallback_candidate"] == "qwen/qwen3-embedding-4b"
    assert d["rerank_hosted_fallback"] is None and d["rerank_hosted_fallback_candidate"]
    # an emitted config (index.json sweeps_adopted) stands in for a missing sweep state
    (root / "bench" / "sweeps" / "state.json").unlink()
    d = R.release_defaults(root, {**cfg, "sweeps_adopted": {"values": {"card_profile": "card0"}, "params": {"a": 1}}})
    assert d["card_profile"] == "card0" and d["params"] == {"a": 1} and d["source"]["params"].startswith("sweeps emitted")


def test_stray_versions_refused_before_anything_is_written(sample, tmp_path):
    idx = copy(sample, tmp_path / "idx")
    import shutil
    shutil.rmtree(idx / "text")
    (idx / "release.json").unlink()
    from paperparse_ext.lit.catalog import open_catalog
    cat = open_catalog(idx / "catalog.sqlite")
    try:
        from paperparse_ext.lit.resolve import upsert
        w = upsert(cat, {"source": "local", "ids": {"arxiv": "2499.00001"}, "title": "Dropped"}, title_match=False)
        cat.add_version(w.work_id, kind="local", paper_id="dropped0000000000", fidelity="chandra",
                        pdf_sha256="d" * 64)
    finally:
        cat.close()
    rc, out, _ = run("run", "release", "--index", idx, "--allow-incomplete-sweeps", "--redo")
    assert rc == 2 and out["error"]["code"] == "catalog_stray_versions"
    assert not (idx / "text").exists() and not (idx / "release.json").exists()


def test_full_release_without_query_profile_records_not_run(tmp_path):
    idx = make_index(tmp_path, sample=False)
    rel = release(idx)
    assert rel["kind"] == "full" and rel["default_pull"] is None and not rel["tiers"]["T2"]["default"]
    assert rel["gates"]["G-PAR"].startswith("not run") and rel["gates"]["G-REL"].startswith("not run")
    rep = json.loads((idx / "reports" / "release.json").read_text())
    assert "parity --index" in rep["next"] and "latency --index" in rep["next"]
    md = (idx / "reports" / "release.md").read_text()
    assert "G-PAR: not run" in md and "G-REL: not run" in md


def test_init_sample_of_takes_the_full_config(tmp_path):
    from index_helpers import clean_tree
    full = tmp_path / "full"
    root = clean_tree(tmp_path, 2)
    rc, out, _ = run("init", "--index", full, "--parsed", root, "--no-rich")
    cfg = json.loads((full / "index.json").read_text())
    cfg.update(embedders=["qwen3-embedding-4b"], reranker="qwen3-reranker-4b", sweeps_adopted={"params": {"a": 1}},
               lex_variants={"porter": {"tokenizer": "porter unicode61 remove_diacritics 2"}})
    (full / "index.json").write_text(json.dumps(cfg))
    s = tmp_path / "s"
    rc, out, err = run("init", "--index", s, "--parsed", root, "--sample", "2", "--sample-of", full)
    assert rc == 0, out
    sc = json.loads((s / "index.json").read_text())
    assert sc["sample"] == 2 and sc["build_id"] == "pilot-2" and sc["embedders"] == ["qwen3-embedding-4b"]
    assert sc["sweeps_adopted"] == {"params": {"a": 1}} and sc["lex_variants"] == cfg["lex_variants"]
    assert sc["sample_of"]["build_id"] == "full" and len(sc["sample_of"]["index_sha256"]) == 64
    assert sc["sample_of"]["defaults"] is None  # the full build has no release yet
    rc, out, _ = run("init", "--index", tmp_path / "s2", "--parsed", root, "--sample-of", full)
    assert rc == 2  # --sample-of needs --sample
    rel = R.build_release(s, sc, files=[], defaults={}, counts={})
    assert rel["kind"] == "sample" and rel["sample_of"] == "full"
    write_json_atomic(full / "release.json", {"schema": "paperparse-release/1", "release_sha256": "a" * 64,
                                              "defaults": {"card_profile": "card1", "params": {"rrf_k": 7}}})
    s3 = tmp_path / "s3"
    rc, out, err = run("init", "--index", s3, "--parsed", root, "--sample", "2", "--sample-of", full)
    sc = json.loads((s3 / "index.json").read_text())
    assert sc["sample_of"]["release_sha256"] == "a" * 64 and sc["sample_of"]["defaults"]["card_profile"] == "card1"
    d = R.release_defaults(s3, sc)  # the sample's defaults start from the full release's
    assert d["card_profile"] == "card1" and d["source"]["card_profile"] == "full release"
    assert d["params"] == {"a": 1} and d["source"]["params"] == "sweeps emitted (index.json)"  # the sweeps win


def test_identity_removes_versions_of_dropped_papers(tmp_path):
    """Addendum C-rules PKG-175: a paper dropped from the inventory keeps no local catalog version."""
    from paperparse_ext.index.stage_identity import prune_stray_versions, stray_paper_ids
    from paperparse_ext.lit.catalog import open_catalog
    cat = open_catalog(tmp_path / "catalog.sqlite")
    try:
        from paperparse_ext.lit.resolve import upsert
        w1 = upsert(cat, {"source": "local", "ids": {"arxiv": "2401.00001"}, "title": "A"}, title_match=False).work_id
        w2 = upsert(cat, {"source": "local", "ids": {"arxiv": "2401.00002"}, "title": "B"}, title_match=False).work_id
        cat.add_version(w1, kind="local", paper_id="p1", fidelity="chandra", pdf_sha256="1" * 64)
        cat.add_version(w2, kind="local", paper_id="p2", fidelity="chandra", pdf_sha256="2" * 64)
        assert stray_paper_ids(cat, {"p1"}) == ["p2"]
        from paperparse_ext.refs.graph import corpus_works
        assert len(corpus_works(cat)) == 2
        assert prune_stray_versions(cat, {"p1"}) == 1
        assert stray_paper_ids(cat, {"p1"}) == [] and corpus_works(cat) == {w1}
        assert cat.get_work(w2) is not None  # the work stays (edges may name it)
    finally:
        cat.close()
    assert R.stray_versions(tmp_path, {"p1"}) == []


def test_identity_stage_prunes_after_a_paper_is_dropped(tmp_path):
    from index_helpers import build, clean_tree, run_stage_offline
    root = clean_tree(tmp_path, 3)
    idx = tmp_path / "idx"
    build(idx, root, stages=("inventory", "bundle", "meta", "identity"))
    import shutil
    victim = sorted(root.rglob("*.chandra"))[0]
    shutil.rmtree(victim)
    for s in ("inventory", "bundle", "meta"):
        rc, out, err = run_stage_offline(idx, s, "--redo")
        assert rc == 0, (s, out)
    rc, out, err = run_stage_offline(idx, "identity", "--redo")
    assert rc == 0, err[-2000:]
    assert out["numbers"]["stray_versions_removed"] == 1 and out["numbers"]["stray_versions"] == 0
    from paperparse_ext.index.stage_inventory import kept_rows
    assert R.stray_versions(idx, {r["paper_id"] for r in kept_rows(idx)}) == []


def test_skill_text_generated_and_checked():
    """The skill text names no command that fails ``--help``, has only name / description in its frontmatter, no
    credential path, home directory, user / host name or ``user@host``; the committed SKILL.md is the generated text
    (commands through ``$PAPERPARSE_REPO``)."""
    import getpass

    from paperparse_ext.index import skilltext
    from paperparse_ext.index.layout import repo_root
    res = skilltext.generate()
    assert res["ok"], res["problems"]
    assert {c["command"] for c in res["commands"]} >= {"search", "find-results", "graph expand", "session search",
                                                        "judge", "paperparse-corpus-remote"}
    committed = (repo_root() / "skills" / "papers-corpus" / "SKILL.md").read_text(encoding="utf-8")
    assert committed == skilltext.render() == res["text"]
    assert "${PAPERPARSE_REPO:?" in committed and skilltext.forbidden(committed) == []
    assert "allow-hosted" in committed and "unless the user asks" in committed
    for bad in ("key in .config/paperparse/openrouter.env", "ssh me@gpu-box.example.org", "C=/Users/x/pp",
                "/home" + "/someone/pp", f"path of {getpass.getuser()} here"):
        assert skilltext.forbidden(bad) != [], bad
    rc, out, _ = run("skill-text")
    assert rc == 0 and out["ok"] and out["text"].startswith("---\nname: papers-corpus\ndescription: ")
    inst = skilltext.generate(Path("/opt/pp"))  # install time: names that checkout, still checked
    assert inst["ok"] and "C=/opt/pp/scripts/paperparse-corpus" in inst["text"] and "PAPERPARSE_REPO" not in inst["text"]
