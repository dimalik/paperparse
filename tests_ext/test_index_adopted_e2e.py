"""PKG-20261128-188 end to end (fakes only): a build whose ``index.json`` carries emitted sweep values produces the
adopted tokenizer (A2), chunking (A3), text form and derived vector form as its default output, releases only what
exists (A8), and is searched with the release's vector set (A11); the same through ``--sample-of`` (A12); a release
copy without its default set says so (A9); ``plan`` (A10)."""

from __future__ import annotations

import io
import json
import shutil
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest
from index_helpers import clean_tree, run, run_stage_offline
from release_helpers import corpus_cli, fake_embedder

M = "qwen3-embedding-0.6b"
PORTER = "porter unicode61 remove_diacritics 2"
VALUES = {"tokenizer": PORTER, "chunk.max_tokens": 200, "chunk.overlap": 0.15, "embedder": M, "text_form": "nohdr",
          "dims": 256, "precision": "int8"}
ASET = f"{M}~nohdr@256.i8"
# the text forms (nohdr) without the records that need refs / BeautifulSoup
RICH = {"section": False, "mention_context": False, "cite_context": False, "table_row": False, "text_forms": True}
CPU = ("inventory", "bundle", "meta", "identity", "chunk", "lex")
_BUILT: dict = {}


def _index_main(*args) -> tuple[int, dict, str]:
    from paperparse_ext.index import config
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = config.main([str(a) for a in args])
    return rc, json.loads(out.getvalue()), err.getvalue()


def _config_file(base: Path, values: dict = VALUES) -> Path:
    p = base / "index-full.json"
    p.write_text(json.dumps({"_comment": "emitted (test)", "rich": RICH, "embedders": [M], "text_forms": ["nohdr"],
                             "sweeps_adopted": {"values": values, "params": {}}}))
    return p


def _stages(idx: Path, *, release: bool = True) -> None:
    for s in CPU:
        rc, out, err = run_stage_offline(idx, s)
        assert rc == 0, (s, out, err[-2000:])
    rc, out, err = run_stage_offline(idx, "embed", "--text-form", "nohdr")
    assert rc == 0, (out, err[-2000:])
    rc, out, err = run("run", "derive", "--index", idx, "--adopted")
    assert rc == 0, (out, err[-2000:])
    rc, out, err = run("run", "ann", "--index", idx, "--adopted")
    assert rc == 0, (out, err[-2000:])
    if release:
        rc, out, err = run("run", "release", "--index", idx)
        assert rc == 0, (out, err[-3000:])


def adopted_build(tmp_path_factory) -> Path:
    """A11: ``init --config`` (emitted values) → inventory … chunk → lex → embed --text-form nohdr → derive --adopted →
    ann --adopted → release (one per session; ``copy`` before writing)."""
    if "full" not in _BUILT:
        base = tmp_path_factory.mktemp("adopted-full")
        parsed = clean_tree(base, 4)
        idx = base / "idx"
        rc, out, err = _index_main("init", "--index", idx, "--config", _config_file(base), "--parsed", parsed,
                                   "--workers", "1")
        assert rc == 0, (out, err)
        _stages(idx)
        _BUILT["full"], _BUILT["parsed"] = idx, parsed
    return _BUILT["full"]


def _copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst, symlinks=True)
    return dst


@pytest.fixture
def qe(monkeypatch):
    from paperparse_ext.corpus import embed as E
    monkeypatch.setattr(E, "query_embedder", lambda model, **kw: E.QueryEmbedder(fake_embedder(), "local",
                                                                                   "local http://fake-embed/v1"))


# --- A11 ----------------------------------------------------------------------------------------------------------

def test_a11_adopted_build_end_to_end_search_uses_the_released_vector_set(tmp_path_factory, qe):
    idx = adopted_build(tmp_path_factory)
    rel = json.loads((idx / "release.json").read_text())
    d = rel["defaults"]
    assert (d["embedder"], d["text_form"], d["vector_form"]) == (M, "nohdr", {"dims": 256, "dtype": "int8"})
    assert d["not_applied"] == [] and d["build"]["vector_set"] == ASET and d["build"]["tokenizer"] == PORTER
    assert d["build"]["chunking"] == {"max_tokens": 200, "overlap": 0.15}
    assert next(c for c in json.loads((idx / "reports" / "release.json").read_text())["checks"]
                if c["name"] == "defaults_not_applied") == {"name": "defaults_not_applied", "value": 0, "threshold": 0,
                                                             "op": "==", "ok": True, "advisory": False}
    rc, out, err = run("verify-release", "--index", idx)
    assert rc == 0, (out, err)
    rc, res = corpus_cli("search", "widgets", "--corpus", idx)
    assert rc == 0, res
    assert res["release_defaults"]["applied"]["vector_set"] == ASET
    assert res["mode"].startswith("hybrid") and res["hits"], res
    assert res["query_embedder"]["ran"] is True
    assert not [x for x in res.get("degraded") or [] if "vector" in x or "mode" in x or "dense" in x], res["degraded"]
    from paperparse_ext.corpus.db import open_db
    store = open_db(idx / "corpus.sqlite")
    try:
        assert store.tokenizer == PORTER
    finally:
        store.close()
    chunk = json.loads((idx / "reports" / "chunk.json").read_text())["params"]
    assert chunk["chunking"]["max_tokens"] == 200 and chunk["chunking"]["overlap"] == 0.15
    assert chunk["chunking_source"] == "sweeps_adopted"
    # status / verify see the derived set's instances (C-172)
    rc, st, _ = run("status", "--index", idx)
    names = {r["stage"] for r in st["stages"]}
    assert f"derive.{ASET}" in names and f"ann.{ASET}" in names and f"embed.{M}~nohdr" in names
    for n in (f"derive.{ASET}", f"ann.{ASET}"):  # (a 4-paper set needs no first-stage build: ann lists none)
        rc, v, _ = run("verify", "--index", idx, "--stage", n)
        assert rc == 0 and not v["shards_bad"] and v["status"] == "done", v
        assert v["shards_ok"] > 0 or n.startswith("ann.")
    rc, g, err = run("gate", "pilot", "--index", idx)
    assert not [f for f in g["failing"] if f["stage"] in ("derive", "ann", "embed", "lex", "chunk")], g["failing"]


# --- A2 / A3 ------------------------------------------------------------------------------------------------------

def test_a2_the_adopted_tokenizer_stems_and_its_manifest_follows_index_json(tmp_path_factory):
    from release_helpers import shared

    from paperparse_ext.index.layout import Layout, read_config
    from paperparse_ext.index.stages import stage_current
    idx = adopted_build(tmp_path_factory)
    lex = json.loads((idx / "reports" / "lex.json").read_text())["params"]
    assert lex["tokenizer"] == PORTER and lex["tokenizer_source"] == "sweeps_adopted"
    rc, res = corpus_cli("search", "gadget", "--corpus", idx, "--mode", "bm25", "-k", "5")
    assert rc == 0 and res["hits"], res  # "gadgets" only under the stemmer
    plain = shared(tmp_path_factory, "sample")
    rc, res = corpus_cli("search", "gadget", "--corpus", plain, "--mode", "bm25", "-k", "5")
    assert rc == 0 and not res["hits"], res
    cfg = read_config(idx)
    assert stage_current(Layout(idx), cfg, "lex")[0]
    other = {**cfg, "sweeps_adopted": {"values": {**VALUES, "tokenizer": "unicode61 remove_diacritics 2"}}}
    ok, why = stage_current(Layout(idx), other, "lex")
    assert not ok and "out of date" in why


def test_a3_adopted_chunks_equal_the_matching_variant_byte_for_byte(tmp_path_factory, tmp_path):
    idx = adopted_build(tmp_path_factory)
    plain = _copy(idx, tmp_path / "plain")  # the same papers and rich settings, with the default configuration
    cfg = json.loads((plain / "index.json").read_text())
    cfg.pop("sweeps_adopted")
    cfg["chunk_variants"] = {"c200-o15": {"max_tokens": 200, "overlap": 0.15}}
    (plain / "index.json").write_text(json.dumps(cfg))
    rc, out, err = run("run", "chunk", "--index", plain, "--variant", "c200-o15")
    assert rc == 0, (out, err[-2000:])
    a = sorted((idx / "chunks").glob("shard-*.jsonl.gz"))
    b = sorted((plain / "chunks.c200-o15").glob("shard-*.jsonl.gz"))
    assert [p.name for p in a] == [p.name for p in b] and a
    for x, y in zip(a, b):
        assert x.read_bytes() == y.read_bytes(), x.name
    rc, out, err = run("run", "chunk", "--index", plain, "--redo")  # the default config's own chunks/ differ
    assert rc == 0, (out, err[-2000:])
    assert (plain / "chunks" / a[0].name).read_bytes() != a[0].read_bytes()


# --- A8 / A9 ------------------------------------------------------------------------------------------------------

def test_a8_a_missing_derived_set_is_not_applied_and_blocks_with_sweeps_adopted(tmp_path_factory, tmp_path):
    idx = _copy(adopted_build(tmp_path_factory), tmp_path / "idx")
    shutil.rmtree(idx / "vectors" / ASET)
    rc, out, err = run("run", "release", "--index", idx)
    assert rc == 1 and out["gate"] == "fail", (out, err[-2000:])
    chk = next(c for c in out["checks"] if c["name"] == "defaults_not_applied")
    assert chk["value"] >= 1 and not chk["advisory"] and not chk["ok"]
    rel = json.loads((idx / "release.json").read_text())
    fields = {x["field"] for x in rel["defaults"]["not_applied"]}
    assert "vector_set" in fields and rel["defaults"]["build"]["vector_set"] is None
    assert "not applied (blocking): vector_set" in (idx / "reports" / "release.md").read_text()


def test_a8_without_sweeps_adopted_the_same_is_a_warning(tmp_path_factory, tmp_path):
    from release_helpers import shared
    idx = _copy(shared(tmp_path_factory, "sample"), tmp_path / "idx")
    st = {"schema": "paperparse-sweeps-state/1", "sweeps": {"S-B3": {"status": "adopted"}},
          "adopted": {"values": {"tokenizer": PORTER, "dims": 256}, "params": {}}}
    (idx / "bench" / "sweeps").mkdir(parents=True, exist_ok=True)
    (idx / "bench" / "sweeps" / "state.json").write_text(json.dumps(st))
    rc, out, err = run("run", "release", "--index", idx, "--redo")
    assert rc == 0 and out["gate"] == "pass", (out, err[-2000:])
    chk = next(c for c in out["checks"] if c["name"] == "defaults_not_applied")
    assert chk["advisory"] and not chk["ok"] and chk["value"] == 2
    assert any("defaults_not_applied" in w for w in out["warnings"])


def test_a9_a_copy_without_the_default_vector_set_names_it_in_degraded(tmp_path_factory, tmp_path, qe):
    idx = _copy(adopted_build(tmp_path_factory), tmp_path / "copy")
    shutil.rmtree(idx / "vectors" / ASET)
    rc, res = corpus_cli("search", "widgets", "--corpus", idx)
    assert rc == 0, res
    assert res["release_defaults"]["applied"]["vector_set_missing"] == ASET
    assert any(ASET in x for x in res.get("degraded") or []), res.get("degraded")


# --- A10 ----------------------------------------------------------------------------------------------------------

def test_a10_plan_names_the_adopted_forms_and_the_runbook_commands(tmp_path_factory, tmp_path):
    from paperparse_ext.index import runbook_check as RC
    idx = adopted_build(tmp_path_factory)
    rc, plan, err = _index_main("plan", "--index", idx)
    assert rc == 0 and plan["warnings"] == [] and "WARN" not in err, (plan["warnings"], err)
    for gone in ("does not apply", "no stage of this build writes", "cannot apply"):
        assert gone not in err and gone not in json.dumps(plan)
    rows = {r["stage"]: r for r in plan["stages"]}
    assert rows[f"derive {ASET}"]["commands"] == ["scripts/paperparse-index run derive --index $PP_INDEX --adopted"]
    assert rows[f"derive {ASET}"]["status"].startswith("done")
    ann = next(r for k, r in rows.items() if k.startswith("ann "))
    assert ann["commands"] == ["scripts/paperparse-index run ann --index $PP_INDEX --adopted"]
    assert ann["status"].startswith("done")
    emb = rows[f"embed {M} ~nohdr"]
    assert "scripts/paperparse-index run embed --index $PP_INDEX --model qwen3-embedding-0.6b --text-form nohdr" \
        in emb["commands"]
    assert "adopted tokenizer" in rows["lex"]["note"] and "max_tokens 200" in rows["chunk"]["note"]
    assert plan["adopted"]["vector_set"] == ASET and plan["vars"]["PP_TEXT_FORM"] == "nohdr"
    runbook = (Path(__file__).resolve().parents[1] / "docs" / "RUNBOOK-h100-index-85k.md").read_text()
    for line in ("scripts/paperparse-index run derive --index $PP_INDEX --adopted",
                 "scripts/paperparse-index run ann --index $PP_INDEX --adopted",
                 "scripts/paperparse-index run embed --index $PP_INDEX --model $PP_EMBEDDER --text-form $PP_TEXT_FORM"):
        assert line in runbook
    for c in (rows[f"derive {ASET}"]["commands"][0], ann["commands"][0]):
        assert RC.check_command(RC.split_commands(c)[0], "5") == ("paperparse-index", None)
    # a native float16 adoption: skip derive, and run derive exits 2 nothing_to_do
    base = tmp_path / "native"
    base.mkdir()
    native = _config_file(base, {"embedder": M, "dims": 1024, "precision": "float16"})
    rc, out, err = _index_main("init", "--index", base / "idx", "--config", native, "--parsed",
                               _BUILT["parsed"], "--workers", "1")
    assert rc == 0, (out, err)
    rc, plan, _ = _index_main("plan", "--index", base / "idx")
    skip = next(r for r in plan["stages"] if r["stage"] == "derive")
    assert rc == 0 and not skip["run"] and skip["why"] == "the adopted vector form is the native float16 set"
    rc, out, _ = run("run", "derive", "--index", base / "idx", "--adopted")
    assert rc == 2 and out["error"]["code"] == "nothing_to_do"


# --- A12 ----------------------------------------------------------------------------------------------------------

def test_a12_the_sample_of_the_adopted_build_holds_every_assertion(tmp_path_factory, tmp_path, qe):
    full = adopted_build(tmp_path_factory)
    sidx = tmp_path / "sample"
    rc, out, err = _index_main("init", "--index", sidx, "--config", _config_file(tmp_path), "--parsed",
                               _BUILT["parsed"], "--sample", "2", "--sample-of", full, "--workers", "1")
    assert rc == 0, (out, err)
    cfg = json.loads((sidx / "index.json").read_text())
    assert cfg["sweeps_adopted"]["values"] == VALUES and cfg["sample"] == 2
    rc, plan, _ = _index_main("plan", "--index", sidx)
    assert rc == 0 and not next(r for r in plan["stages"] if r["stage"] == "sweeps")["run"]
    _stages(sidx)
    assert not (sidx / "bench" / "sweeps").exists()  # no sweep ran on it
    rel = json.loads((sidx / "release.json").read_text())
    d = rel["defaults"]
    assert d["not_applied"] == [] and d["build"]["vector_set"] == ASET and d["build"]["tokenizer"] == PORTER
    pull = (sidx / "release-files-sample.txt").read_text().splitlines()
    assert any(p.startswith(f"vectors/{ASET}/") for p in pull) and any(p.startswith(f"ann/{ASET}/") for p in pull)
    rc, res = corpus_cli("search", "widgets", "--corpus", sidx)
    assert rc == 0 and res["release_defaults"]["applied"]["vector_set"] == ASET and res["mode"].startswith("hybrid")
    assert not [x for x in res.get("degraded") or [] if "vector" in x or "dense" in x]


# --- review follow-ups (PKG-188 CHANGES REQUIRED) ---------------------------------------------------------------

def _binary_build(tmp_path_factory, tmp_path) -> Path:
    """A copy of the A11 build adopting the sign-bit first stage, with a real ``binary`` build on the derived set."""
    idx = _copy(adopted_build(tmp_path_factory), tmp_path / "bin")
    p = idx / "index.json"
    cfg = json.loads(p.read_text())
    cfg["sweeps_adopted"]["values"]["ann.type"] = "binary"
    p.write_text(json.dumps(cfg))
    rc, out, err = run("run", "ann", "--index", idx, "--adopted", "--types", "binary", "--redo")
    assert rc == 0 and out["numbers"]["built_now"] == ["binary/sign"], (out, err[-2000:])
    rc, out, err = run("run", "release", "--index", idx, "--redo")
    assert rc == 0, (out, err[-2000:])
    return idx


def test_a_real_first_stage_on_the_derived_set_is_released_and_searched(tmp_path_factory, tmp_path, qe):
    idx = _binary_build(tmp_path_factory, tmp_path)
    d = json.loads((idx / "release.json").read_text())["defaults"]
    assert d["first_stage"] == "binary" and d["build"]["first_stage_build"] == "binary/sign" and d["not_applied"] == []
    assert (idx / "ann" / ASET / "binary" / "sign" / "meta.json").is_file()
    rc, res = corpus_cli("search", "widgets", "--corpus", idx)
    assert rc == 0 and res["hits"] and res["mode"].startswith("hybrid"), res
    assert res["release_defaults"]["applied"]["first_stage"] == "binary"
    assert res["release_defaults"]["applied"]["vector_set"] == ASET
    assert not [x for x in res.get("degraded") or [] if "vector" in x or "dense" in x or "first stage" in x]


def test_release_requires_the_exact_tuned_build_of_ann_key(tmp_path_factory, tmp_path):
    """Review item 1: params naming ``ann_key`` need ``ann/<set>/<type>/<ann_key>/``; another build of the type is not
    enough."""
    from paperparse_ext.index import release as RL
    idx = _binary_build(tmp_path_factory, tmp_path)
    cfg = json.loads((idx / "index.json").read_text())
    st = {"schema": "paperparse-sweeps-state/1", "sweeps": {"S-N": {"status": "adopted"}},
          "adopted": {"values": {**VALUES, "ann.type": "binary"}, "params": {"ann_key": "sign"}}}
    (idx / "bench" / "sweeps").mkdir(parents=True, exist_ok=True)
    (idx / "bench" / "sweeps" / "state.json").write_text(json.dumps(st))
    d = RL.release_defaults(idx, cfg)
    assert d["build"]["first_stage_build"] == "binary/sign" and d["not_applied"] == []
    st["adopted"]["params"]["ann_key"] = "tuned-elsewhere"
    (idx / "bench" / "sweeps" / "state.json").write_text(json.dumps(st))
    d = RL.release_defaults(idx, cfg)
    assert d["build"]["first_stage_build"] is None
    assert [x for x in d["not_applied"] if x["field"] == "first_stage"] == [{
        "field": "first_stage", "adopted": "binary/tuned-elsewhere", "effective": None, "severity": "blocking",
        "why": f"no build ann/{ASET}/binary/tuned-elsewhere/ (run ann --adopted --types binary; on a --sample-of "
               f"build `run ann --adopted` also builds the full release's tuned key; on the full build the S-N "
               f"sweep builds it)"}]


def test_the_width_cut_follows_an_explicit_vector_set_too(tmp_path_factory, qe):
    idx = adopted_build(tmp_path_factory)
    rc, res = corpus_cli("search", "widgets", "--corpus", idx, "--model", M, "--params",
                         json.dumps({"vector_set": ASET}))
    assert rc == 0 and res["mode"].startswith("hybrid") and res["hits"], res
    assert "vector_set" not in res["release_defaults"]["applied"]  # not from the release: the explicit one
    assert not [x for x in res.get("degraded") or [] if "dimension" in x or "dense" in x]


def test_width_cut_numerics():
    import numpy as np

    from paperparse_ext.corpus.cli import _WidthCut

    class Inner:
        model_id = M

        def embed_query(self, text, **kw):
            return np.arange(1, 9, dtype=np.float32)
    v = _WidthCut(Inner(), 3).embed_query("q")
    want = np.array([1, 2, 3], np.float32) / np.linalg.norm([1, 2, 3])
    assert v.shape == (3,) and np.allclose(v, want, atol=1e-7) and abs(float(np.linalg.norm(v)) - 1) < 1e-6
    assert _WidthCut(Inner(), 3).model_id == M
    assert np.array_equal(_WidthCut(Inner(), 16).embed_query("q"), np.arange(1, 9, dtype=np.float32))  # never widened


def test_card_dense_under_a_cut_set_is_not_applied_warned_and_degraded(tmp_path_factory, tmp_path, qe):
    """Review ruling: card vectors stay at the native width. The release lists it as not applied (blocking with
    sweeps_adopted), plan warns, and a search that asks for card-dense names the degradation."""
    idx = _copy(adopted_build(tmp_path_factory), tmp_path / "cards")
    rc, out, err = run_stage_offline(idx, "cards")
    assert rc == 0, (out, err[-2000:])
    rc, res = corpus_cli("search", "widgets", "--corpus", idx, "--target", "paper", "--lists",
                         "chunk-bm25,card-dense", "--card-profile", "card0")
    assert rc == 0, res
    notes = [x for x in res.get("degraded") or [] if "card-dense" in x]
    assert notes and "vector dimension mismatch: card vectors [1024], query 256" in notes[0], res.get("degraded")
    p = idx / "index.json"
    cfg = json.loads(p.read_text())
    cfg["sweeps_adopted"]["values"]["lists.card-dense"] = True
    p.write_text(json.dumps(cfg))
    rc, plan, err = _index_main("plan", "--index", idx)
    assert rc == 2 and any("card-dense" in w for w in plan["warnings"]) and "WARN" in err
    rc, out, err = run("run", "release", "--index", idx, "--redo")
    assert rc == 1, (out, err[-1500:])
    rel = json.loads((idx / "release.json").read_text())
    assert [x["field"] for x in rel["defaults"]["not_applied"]] == ["lists"]
    assert rel["defaults"]["not_applied"][0]["adopted"] == "card-dense"


def test_derive_and_ann_on_a_chunk_variant_set(tmp_path_factory, tmp_path):
    idx = _copy(adopted_build(tmp_path_factory), tmp_path / "var")
    p = idx / "index.json"
    cfg = json.loads(p.read_text())
    cfg["chunk_variants"] = {"c300-o0": {"max_tokens": 300, "overlap": 0.0}}
    p.write_text(json.dumps(cfg))
    assert run("run", "chunk", "--index", idx, "--variant", "c300-o0")[0] == 0
    rc, out, err = run_stage_offline(idx, "embed", "--variant", "c300-o0")
    assert rc == 0, (out, err[-1500:])
    rc, out, err = run("run", "derive", "--index", idx, "--model", M, "--variant", "c300-o0", "--dims", "128")
    vset = f"{M}+c300-o0@128"
    assert rc == 0 and out["stage"] == f"derive.{vset}", (out, err[-1500:])
    man = json.loads((idx / "state" / f"derive.{vset}.json").read_text())
    assert man["instance"] == {"model": M, "text_form": "hdr", "dims": 128, "int8": False, "variant": "c300-o0"}
    assert json.loads((idx / "vectors" / vset / "meta.json").read_text())["dim"] == 128
    rc, out, err = run("run", "ann", "--index", idx, "--model", M, "--variant", "c300-o0", "--dims", "128")
    assert rc == 0 and out["stage"] == f"ann.{vset}", (out, err[-1500:])


def test_e3_an_unrelated_failed_derive_instance_never_blocks_ann_on_another_set(tmp_path_factory, tmp_path):
    idx = _copy(adopted_build(tmp_path_factory), tmp_path / "e3")
    for dims in ("128", "512"):
        rc, out, err = run("run", "derive", "--index", idx, "--model", M, "--text-form", "nohdr", "--dims", dims)
        assert rc == 0, (out, err[-1500:])
    bad = idx / "state" / f"derive.{M}~nohdr@512.json"
    m = json.loads(bad.read_text())
    m.update(status="failed", gate=None)
    bad.write_text(json.dumps(m))
    rc, out, err = run("run", "ann", "--index", idx, "--model", M, "--text-form", "nohdr", "--dims", "128")
    assert rc == 0 and out["stage"] == f"ann.{M}~nohdr@128", (out, err[-1500:])


def test_e12_s_n_after_run_ann_on_the_same_set_and_run_sweeps(tmp_path_factory, tmp_path):
    """Review E12: `run ann` (3.7 / 5.7) and then S-N's grid on the same set: the grid runs as ann.<set>+sn, the plain
    instance stays current, and the sweeps finish."""
    from paperparse_ext.findbench import sweep as S
    from paperparse_ext.findbench import sweep_run as SR
    from paperparse_ext.index.layout import Layout, read_config
    from paperparse_ext.index.stages import stage_current
    from bench_helpers import bench_index  # lex + benchsets passed (the sweeps stage needs them)
    idx = _copy(bench_index(tmp_path_factory), tmp_path / "e12")
    p = idx / "index.json"
    cfg = json.loads(p.read_text())
    cfg["sweeps_adopted"] = {"values": {"embedder": M, "dims": 256, "lists.chunk-dense": True}, "params": {}}
    p.write_text(json.dumps(cfg))
    vset = f"{M}@256"
    rc, out, err = run_stage_offline(idx, "embed")
    assert rc == 0, (out, err[-1500:])
    assert run("run", "derive", "--index", idx, "--adopted")[0] == 0
    rc, out, err = run("run", "ann", "--index", idx, "--adopted", "--types", "binary")  # 3.7 / 5.7
    assert rc == 0, (out, err[-1500:])
    sn = {"id": "S-N", "title": "ann", "kind": "first_stage", "rule": "first_stage",
          "params": {"ann.type": ["hnsw"], "ann.hnsw.M": [16], "ann.hnsw.efConstruction": [100],
                     "ann.hnsw.efSearch": [32, 64]},
          "default": {"ann.type": "hnsw", "ann.hnsw.M": 16, "ann.hnsw.efConstruction": 100, "ann.hnsw.efSearch": 32},
          "joint": False, "sets": {"primary": [], "must_not_lose": []}, "primary_metric": "ann_recall@100",
          "secondary": [], "min_gain": 0, "tiebreak": [], "needs": "rebuild:ann", "where": "L", "depends_on": [],
          "floors": {"recall_at_100": 0.0, "recall_at_10": 0.0}}
    f = tmp_path / "sweeps.json"
    f.write_text(json.dumps({"schema": S.SCHEMA, "sweeps": [sn]}))
    code, res = SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    rec = S.load_state(idx)["sweeps"].get("S-N")
    assert rec, (code, res)
    assert code == S.EXIT_OK and rec["status"] == "adopted" and rec["vector_set"] == vset, (res, rec)
    assert res["builds_failed"] == [] and any(b.startswith("ann ") for b in res["built"])
    cfg = read_config(idx)
    assert cfg.get("ann_grid") is None  # index.json untouched
    assert stage_current(Layout(idx), cfg, f"ann.{vset}")[0] and stage_current(Layout(idx), cfg, f"ann.{vset}+sn")[0]
    assert (idx / "ann" / vset / "recall.sn.json").is_file() and (idx / "ann" / vset / "binary" / "sign").is_dir()
    code, res = SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)  # again: nothing to do
    assert code == S.EXIT_OK and res["built"] == []


# --- re-check: the sample builds the first stage its inherited ann_key names ----------------------------------

def _big_full(tmp_path_factory) -> Path:
    """A 16-paper full build with the adopted values (enough rows for an IVF-PQ build on a 12-paper sample)."""
    if "big" not in _BUILT:
        base = tmp_path_factory.mktemp("adopted-big")
        parsed = clean_tree(base, 16)
        idx = base / "idx"
        rc, out, err = _index_main("init", "--index", idx, "--config", _config_file(base), "--parsed", parsed,
                                   "--workers", "1")
        assert rc == 0, (out, err)
        _stages(idx)
        _BUILT["big"], _BUILT["big_parsed"] = idx, parsed
    return _BUILT["big"]


def _tuned_full(tmp_path_factory, tmp_path, ann_type: str, key: str, *, sweep_grid: dict | None) -> Path:
    full = _copy(_big_full(tmp_path_factory), tmp_path / "full")
    if sweep_grid:  # the full build's S-N sweep instance made the tuned build
        rc, out, err = run("run", "ann", "--index", full, "--adopted", "--types", ann_type, "--sweep-grid",
                           json.dumps(sweep_grid))
        assert rc == 0 and out["stage"] == f"ann.{ASET}+sn", (out, err[-1500:])
    st = {"schema": "paperparse-sweeps-state/1", "sweeps": {"S-N": {"status": "adopted"}},
          "adopted": {"values": {**VALUES, "ann.type": ann_type}, "params": {"ann_key": key}}}
    (full / "bench" / "sweeps").mkdir(parents=True, exist_ok=True)
    (full / "bench" / "sweeps" / "state.json").write_text(json.dumps(st))
    return full


def _sample_of(full: Path, tmp_path) -> tuple[Path, int, dict]:
    sidx = tmp_path / "sample"
    rc, out, err = _index_main("init", "--index", sidx, "--config", _config_file(tmp_path), "--parsed",
                               _BUILT["big_parsed"], "--sample", "12", "--sample-of", full, "--workers", "1")
    assert rc == 0, (out, err)
    _stages(sidx, release=False)
    rc, out, err = run("run", "release", "--index", sidx)
    return sidx, rc, out


def test_a_sample_builds_the_full_releases_tuned_hnsw_key(tmp_path_factory, tmp_path, qe):
    from paperparse_ext.index.stage_ann import GRID_DEFAULTS
    key = "M8-efc40"
    assert 8 not in GRID_DEFAULTS["hnsw"]["M"]  # not a default-grid build
    full = _tuned_full(tmp_path_factory, tmp_path, "hnsw", key,
                       sweep_grid={"hnsw": {"M": [8], "efConstruction": [40], "efSearch": [16]}})
    rc, out, err = run("run", "release", "--index", full, "--redo")
    assert rc == 0, (out, err[-1500:])
    fd = json.loads((full / "release.json").read_text())["defaults"]
    assert fd["first_stage"] == "hnsw" and fd["params"]["ann_key"] == key and fd["not_applied"] == []
    sidx, rc, out = _sample_of(full, tmp_path)
    assert rc == 0 and out["gate"] == "pass", out
    man = json.loads((sidx / "state" / f"ann.{ASET}.json").read_text())
    assert man["instance"]["adopted_build"] == {"type": "hnsw", "key": key, "params": {"M": 8, "efConstruction": 40}}
    d = json.loads((sidx / "release.json").read_text())["defaults"]
    assert d["build"]["first_stage_build"] == f"hnsw/{key}" and d["not_applied"] == []
    rc, res = corpus_cli("search", "widgets", "--corpus", sidx)
    assert rc == 0 and res["hits"] and res["mode"].startswith("hybrid"), res
    assert res["release_defaults"]["applied"]["first_stage"] == "hnsw"
    assert res["release_defaults"]["applied"]["params"]["ann_key"] == key
    assert not [x for x in res.get("degraded") or [] if "vector" in x or "dense" in x or "first stage" in x]


def test_a_clamped_ivfpq_key_is_advisory_on_the_sample_and_blocking_on_the_full_build(tmp_path_factory, tmp_path):
    key = "nlist16384-m32"
    full = _tuned_full(tmp_path_factory, tmp_path, "ivfpq", key, sweep_grid=None)
    rc, out, err = run("run", "release", "--index", full, "--redo")
    assert rc == 1 and out["gate"] == "fail", (out, err[-1500:])  # the full build: blocking
    fna = json.loads((full / "release.json").read_text())["defaults"]["not_applied"]
    assert [(x["field"], x["severity"]) for x in fna] == [("first_stage", "blocking")]
    sidx, rc, out = _sample_of(full, tmp_path)
    assert rc == 0 and out["gate"] == "pass", out
    top = json.loads((sidx / "ann" / ASET / "meta.json").read_text())["adopted_build"]
    assert top["adopted_key"] == key and top["clamped"] and top["built_key"].startswith("nlist") \
        and top["built_key"].endswith("-m32") and top["built_key"] != key
    d = json.loads((sidx / "release.json").read_text())["defaults"]
    assert d["build"]["adopted_key"] == key and d["build"]["built_key"] == top["built_key"]
    assert d["not_applied"] == [{"field": "first_stage", "adopted": f"ivfpq/{key}",
                                 "effective": f"ivfpq/{top['built_key']}", "severity": "advisory",
                                 "why": "clamped for sample size"}]
    chk = {c["name"]: c for c in out["checks"]}
    assert chk["defaults_not_applied"]["ok"] and chk["defaults_not_applied_advisory"]["value"] == 1
    assert any("defaults_not_applied_advisory" in w for w in out["warnings"])


def test_the_chunk_variant_name_sn_is_reserved(tmp_path_factory, tmp_path):
    from paperparse_ext.index.config import ConfigError, validate_config
    with pytest.raises(ConfigError, match="reserved"):
        validate_config({"chunk_variants": {"sn": {"max_tokens": 200}}})
    idx = _copy(adopted_build(tmp_path_factory), tmp_path / "sn")
    p = idx / "index.json"
    cfg = json.loads(p.read_text())
    cfg["chunk_variants"] = {"sn": {"max_tokens": 200}}
    p.write_text(json.dumps(cfg))
    for args in (("run", "chunk", "--index", idx, "--variant", "sn"),
                 ("run", "embed", "--index", idx, "--model", M, "--variant", "sn"),
                 ("run", "derive", "--index", idx, "--model", M, "--variant", "sn", "--dims", "128")):
        rc, out, _ = run(*args)
        assert rc == 2 and "reserved" in out["error"]["message"], (args, out)
