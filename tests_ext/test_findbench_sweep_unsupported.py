"""PKG-20261128-188: the sweep runner on an adopted build (A6, A7) and with serve profiles marked unsupported
(B3–B10), on the fixtures of ``test_findbench_sweep`` / ``test_findbench_sweep_state``."""

from __future__ import annotations

import json

import numpy as np
import pytest

from paperparse_ext.findbench import sweep as S
from paperparse_ext.findbench import sweep_report as R
from paperparse_ext.findbench import sweep_run as SR
from test_findbench_sweep import SA, _file, idx  # noqa: F401
from test_findbench_sweep_state import SN, _dense_index, by_values, force

M = "qwen3-embedding-0.6b"
P = "rerank-qwen3-4b"
REASON = "OOM at start on this server"
PORTER = "porter unicode61 remove_diacritics 2"
STOCK = "unicode61 remove_diacritics 2"


@pytest.fixture(autouse=True)
def _plenty_of_disk(monkeypatch):
    monkeypatch.setattr(SR, "free_bytes", lambda root: 1 << 50)


def _mark(monkeypatch, marks: dict | None):
    """The runner's view of the marks (``Services.unsupported_profiles``, the dataclass override)."""
    ts = dict(SR.TEST_SERVICES or {})
    if marks is None:
        ts.pop("unsupported_profiles", None)
    else:
        ts["unsupported_profiles"] = marks
    monkeypatch.setattr(SR, "TEST_SERVICES", ts)


MARK = {P: {"reason": REASON, "source": "index.json"}}
# a default arm and two candidates: one waits for the reranker of P, the other (agg) runs on the CPU
SX = dict(SA, id="S-X", title="mixed", params={"rerank_model": ["none", "qwen3-reranker-4b"], "agg": ["max", "sum3"]},
          default={"rerank_model": "none", "agg": "max"})
SRR = dict(SA, id="S-R", title="rerank", params={"rerank_model": ["none", "qwen3-reranker-4b"]},
           default={"rerank_model": "none"})
SR2 = dict(SA, id="S-R2", title="rerank pool", params={"rerank_pool": [50, 100]}, default={"rerank_pool": 100},
           requires={"rerank": True}, depends_on=["S-R"])
SDEF = dict(SA, id="S-D", title="default needs P", params={"rerank_model": ["qwen3-reranker-4b", "none"]},
            default={"rerank_model": "qwen3-reranker-4b"})
ARM_RR = "S-X:rerank_model=qwen3-reranker-4b,agg=max"


def _adopt(idx, values):
    p = idx / "index.json"
    cfg = json.loads(p.read_text())
    cfg["sweeps_adopted"] = {"values": values, "params": {}}
    p.write_text(json.dumps(cfg))


# --- A6 / A7 ------------------------------------------------------------------------------------------------------

def test_a6_the_build_default_maps_to_no_variant_and_the_stock_tokenizer_to_one(idx, monkeypatch):
    from paperparse_ext.corpus.db import open_db
    _dense_index(idx, monkeypatch, {"tokenizer": PORTER, "chunk.max_tokens": 200, "chunk.overlap": 0.15})
    build = SR.build_defaults(idx)
    assert build == {"tokenizer": PORTER, "chunking": {"max_tokens": 200, "overlap": 0.15}}
    store = open_db(idx / "corpus.sqlite")
    try:
        acc, _ = SR.starting_state(idx, {"sweeps": []})
        base, inv = SR.base_variant(idx, store, acc)
    finally:
        store.close()
    assert "db" not in base and "chunk_variant" not in base and base["embedder"] == M
    sv = SR.Services(idx, where="L", status_fn=lambda p: [])
    needs = SR.prerequisites(idx, base, sv, ["a query"], sweep_where="L", build_now=False)
    assert not [b for n in needs for b in n.build or [] if b["kind"] in ("lex", "chunk", "embed")]
    assert not [n for n in needs if "variant" in n.what or "vector set" in n.what]
    sb3 = {"id": "S-B3", "params": {"tokenizer": [STOCK, PORTER]}, "default": {"tokenizer": PORTER}}
    arms = {a["values"]["tokenizer"]: a for a in S.expand(sb3, {})}
    v, _ = S.make_variant(sb3, arms[STOCK], base, build=build)
    assert v["db"] == "unicode61" and SR._tokenizer_of("unicode61") == STOCK
    v, _ = S.make_variant(sb3, arms[PORTER], base, build=build)
    assert "db" not in v
    sc = {"id": "S-C", "params": {"chunk.max_tokens": [200, 400], "chunk.overlap": [0.15, 0.0]},
          "default": {"chunk.max_tokens": 200, "chunk.overlap": 0.15}}
    got = {(a["values"]["chunk.max_tokens"], a["values"]["chunk.overlap"]):
           S.make_variant(sc, a, base, build=build)[0].get("chunk_variant") for a in S.expand(sc, {})}
    assert got[(200, 0.15)] is None and got[(400, 0.15)] == "c400-o15" and got[(200, 0.0)] == "c200-o0"
    # build=None: exactly today's behaviour
    plain = {"name": "b", "lists": ["chunk-bm25"], "mode": "bm25"}
    for s_ in (sb3, sc):
        for a in S.expand(s_, {}):
            assert S.make_variant(s_, a, plain) == S.make_variant(s_, a, plain, build=None)
    assert S.make_variant(sb3, arms[STOCK], plain)[0].get("db") is None
    assert S.make_variant(sb3, arms[PORTER], plain)[0]["db"] == "porter"


def test_a7_s_n_on_a_derived_set_queues_derive_then_ann_and_reads_its_table(idx, tmp_path, monkeypatch):
    _dense_index(idx, monkeypatch, {"dims": 256, "precision": "int8"})
    vset = f"{M}@256.i8"
    monkeypatch.setattr(SR, "_stage_current", lambda root, name: not name.startswith(("derive.", "ann.")))
    builds = []
    monkeypatch.setattr(SR, "perform_build", lambda root, b, services: builds.append(b) or f"{b['kind']} ok")
    f = _file(tmp_path, [SN])
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False, rounds=1)
    st = S.load_state(idx)["sweeps"]["S-N"]
    assert st["status"] == "pending" and f"vectors/{vset}" in st["why"]
    assert [b["kind"] for b in builds] == ["derive", "ann"]
    assert (builds[0]["dims"], builds[0]["int8"]) == (256, True) and (builds[1]["dims"], builds[1]["int8"]) == (256, True)
    assert st["commands"][0].startswith(f"paperparse-index run derive --model {M} --dims 256 --int8")
    d = idx / "ann" / vset
    d.mkdir(parents=True)
    rows = [{"type": "hnsw", "key": k, "ef_search": ef, "nprobe": None, "rescore": None, "recall_at_10": 0.99,
             "recall_at_100": 0.99, "p95_ms": p, "rank_ms": p}
            for k, ef, p in (("M16-efc200", 64, 3.0), ("M16-efc200", 128, 4.0), ("M32-efc200", 64, 2.0),
                             ("M32-efc200", 128, 2.5))]
    (d / "recall.sn.json").write_text(json.dumps({"rows": rows}))
    monkeypatch.setattr(SR, "_stage_current", lambda root, name: True)
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False, rounds=1)
    st = S.load_state(idx)["sweeps"]["S-N"]
    assert st["status"] == "adopted" and st["vector_set"] == vset and st["adopted_arm"] == "hnsw/M32-efc200"
    from paperparse_ext.findbench import sweep_index as SI
    calls = []

    def spy(root, name, *, options=None, variant=None, redo=False):
        calls.append((name, options))
        return 0, {}
    SI.derive_stage(idx, M, dims=256, int8=True, run_stage=spy)
    SI.ann_grid(idx, M, {"hnsw": {"M": [16]}}, types=["hnsw"], dims=256, int8=True, run_stage=spy)
    assert calls[0] == ("derive", {"model": M, "text_form": None, "variant": None, "dims": 256, "int8": True})
    assert calls[1][1]["dims"] == 256 and calls[1][1]["int8"] is True


# --- B3 / B8 ------------------------------------------------------------------------------------------------------

def test_b3_an_arm_waiting_for_a_marked_profile_is_dropped_and_the_sweep_finishes(idx, tmp_path, monkeypatch):
    _mark(monkeypatch, MARK)
    force(monkeypatch, by_values({"S-X": [{"agg": "sum3"}]}))
    built = []
    monkeypatch.setattr(SR, "perform_build", lambda root, b, services: built.append(b) or "x")
    code, out = SR.drive(idx, sweeps_file=_file(tmp_path, [SX]), where="L", judge="off", check_preflight=False)
    st = S.load_state(idx)
    rec = st["sweeps"]["S-X"]
    assert code == S.EXIT_OK and rec["status"] == "adopted" and rec["adopted_values"]["agg"] == "sum3", (out, rec)
    assert rec["not_applicable"][ARM_RR] == f"not applicable (profile {P} unsupported: {REASON})"
    assert rec["dropped"] == {ARM_RR: {"profile": P, "reason": REASON}}
    assert ARM_RR not in rec["arms"] and "S-X:rerank_model=none,agg=sum3" in rec["arms"]
    assert built == [] and out["next"] is None and P not in json.dumps(out.get("builds_waiting"))
    assert st["unsupported_profiles"] == MARK


def test_b8_without_a_mark_the_same_sweep_waits_for_the_server(idx, tmp_path, monkeypatch):
    force(monkeypatch, by_values({"S-X": [{"agg": "sum3"}]}))
    code, out = SR.drive(idx, sweeps_file=_file(tmp_path, [SX]), where="L", judge="off", check_preflight=False)
    rec = S.load_state(idx)["sweeps"]["S-X"]
    assert code == S.EXIT_PENDING and rec["status"] == "pending" and rec["servers"] == [P] and "dropped" not in rec
    assert out["next"] == f"S-X: scripts/serve-model.sh {P} start"


# --- B4 / B5 ------------------------------------------------------------------------------------------------------

def test_b4_every_candidate_dropped_default_kept_dependents_emit_and_release(idx, tmp_path, monkeypatch):
    _mark(monkeypatch, MARK)
    f = _file(tmp_path, [SRR, SR2])
    code, out = SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    st = S.load_state(idx)
    r = st["sweeps"]["S-R"]
    assert r["status"] == "default kept" and "not applicable" in r["why"] and r["dropped"], r
    assert st["sweeps"]["S-R2"]["status"] in S.FINAL and code == S.EXIT_OK, out
    out_cfg = R.emit_config(S.load(f), st, {"schema": "x"})  # no longer refuses
    assert out_cfg["sweeps_adopted"]["dropped_arms"] == {"S-R": {"S-R:rerank_model=qwen3-reranker-4b": {
        "profile": P, "reason": REASON}}}
    from index_helpers import run
    rc, rep, err = run("run", "release", "--index", idx)
    assert not (rc == 2 and (rep.get("error") or {}).get("code") == "sweeps_not_final"), (rep, err[-1500:])


def test_b5_a_default_arm_waiting_for_a_marked_profile_blocks_the_sweep(idx, tmp_path, monkeypatch):
    _mark(monkeypatch, MARK)
    SR.drive(idx, sweeps_file=_file(tmp_path, [SDEF]), where="L", judge="off", check_preflight=False)
    rec = S.load_state(idx)["sweeps"]["S-D"]
    assert rec["status"] == "blocked" and rec["why"] == f"default arm needs profile {P} (unsupported: {REASON})"
    assert not rec.get("dropped")
    _mark(monkeypatch, None)  # un-marked: back to waiting for the server (never left blocked)
    SR.drive(idx, sweeps_file=_file(tmp_path, [SDEF]), where="L", judge="off", check_preflight=False)
    assert S.load_state(idx)["sweeps"]["S-D"]["status"] == "pending"


# --- B6 -----------------------------------------------------------------------------------------------------------

def test_b6_an_arm_whose_artefacts_exist_is_not_dropped(idx, monkeypatch):
    from paperparse_ext.findbench.ladder import QVECS_DIR
    from paperparse_ext.findbench.run import QvecCache
    _dense_index(idx, monkeypatch)
    texts = ["a query", "another query"]
    v = {"name": "x", "lists": ["chunk-bm25", "chunk-dense"], "mode": "hybrid", "embedder": M}
    marks = {"embed-qwen3-0.6b": {"reason": "OOM", "source": "index.json"}}
    sv = SR.Services(idx, where="L", status_fn=lambda p: [], unsupported_profiles=marks)
    needs = SR.prerequisites(idx, v, sv, texts, sweep_where="L")
    assert SR._waits_for_unsupported(needs, sv.unsupported()) == "embed-qwen3-0.6b"  # query vectors missing
    cache = QvecCache(idx / QVECS_DIR)
    rng = np.random.default_rng(0)
    cache.add(M, {cache.key_for(M, t): rng.standard_normal(1024).astype(np.float32) for t in texts})
    needs = SR.prerequisites(idx, v, sv, texts, sweep_where="L")
    assert needs == [] and SR._waits_for_unsupported(needs, sv.unsupported()) is None  # runs as before


# --- B7 -----------------------------------------------------------------------------------------------------------

def test_b7_keys_change_only_with_a_referenced_mark_never_with_its_reason(idx, tmp_path, monkeypatch):
    force(monkeypatch, by_values({}))
    f = _file(tmp_path, [SA])
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    k0 = S.load_state(idx)["sweeps"]["S-A"]["key"]
    _mark(monkeypatch, {"embed-qwen3-8b": {"reason": "x", "source": "index.json"}})  # not referenced by S-A
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    assert S.load_state(idx)["sweeps"]["S-A"]["key"] == k0
    ctx = SR._Ctx.__new__(SR._Ctx)  # the key function on a referenced profile, directly
    ctx.services = SR.Services(idx, where="L", status_fn=lambda p: [], unsupported_profiles={})
    vs = [{"name": "a", "embedder": M, "lists": ["chunk-dense"]},
          {"name": "b", "lists": ["chunk-bm25"], "rerank": {"model": "qwen3-reranker-4b", "endpoint_profile": P}}]
    assert SR._referenced_profiles(ctx, vs) == {"embed-qwen3-0.6b", P}
    monkeypatch.setattr(SR, "_pool_digest", lambda ctx, names: "j")
    monkeypatch.setattr(SR, "_fingerprints", lambda ctx, variants: {"f": 1})
    ctx.split, ctx.qdigest = {"sha256": "s"}, "q"
    k_none = SR._search_key(ctx, SA, {}, {}, vs, "gold")
    ctx.services = SR.Services(idx, where="L", unsupported_profiles={"embed-qwen3-8b": {"reason": "x"}})
    assert SR._search_key(ctx, SA, {}, {}, vs, "gold") == k_none  # an unreferenced mark: same key
    ctx.services = SR.Services(idx, where="L", unsupported_profiles={P: {"reason": "one"}})
    k_p = SR._search_key(ctx, SA, {}, {}, vs, "gold")
    assert k_p != k_none
    ctx.services = SR.Services(idx, where="L", unsupported_profiles={P: {"reason": "reworded"}})
    assert SR._search_key(ctx, SA, {}, {}, vs, "gold") == k_p  # the reason is not hashed
    ctx.services = SR.Services(idx, where="L", unsupported_profiles={})
    assert SR._search_key(ctx, SA, {}, {}, vs, "gold") == k_none  # un-marked: the original key


def test_b7_marking_re_evaluates_the_referencing_final_sweep_only(idx, tmp_path, monkeypatch):
    force(monkeypatch, by_values({}))
    f = _file(tmp_path, [SA, SX])
    _mark(monkeypatch, {})
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    st = S.load_state(idx)["sweeps"]
    ka = st["S-A"]["key"]
    assert st["S-X"]["status"] == "pending"
    _mark(monkeypatch, MARK)
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    st = S.load_state(idx)["sweeps"]
    assert st["S-A"]["key"] == ka and st["S-X"]["status"] in S.FINAL and st["S-X"]["dropped"]
    kx = st["S-X"]["key"]
    _mark(monkeypatch, {P: {"reason": "reworded", "source": "index.json"}})
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    log = (idx / "logs" / "sweeps.log").read_text()
    assert S.load_state(idx)["sweeps"]["S-X"]["key"] == kx and "S-X: default kept (current; not re-run)" in log
    _mark(monkeypatch, {})
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    assert S.load_state(idx)["sweeps"]["S-X"]["status"] == "pending"  # --supported: today's behaviour again


# --- B9 / B10 -----------------------------------------------------------------------------------------------------

def test_b9_report_and_emit_config_carry_the_marks_and_init_accepts_them(idx, tmp_path, monkeypatch):
    from paperparse_ext.index.config import ConfigError, validate_config
    _mark(monkeypatch, {**MARK, "rerank-qwen3-8b": {"reason": "repo says no", "source": "serve/profiles.json"}})
    force(monkeypatch, by_values({}))
    f = _file(tmp_path, [SX])
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    md = (idx / "reports" / "sweeps.md").read_text()
    assert "## Unsupported profiles" in md and f"| {P} | {REASON} | index.json | S-X: {ARM_RR} |" in md
    assert f"- {ARM_RR}: not applicable (profile {P} unsupported: {REASON})" in md
    st = S.load_state(idx)
    out = R.emit_config(S.load(f), st, {"schema": "x"})
    assert out["unsupported_profiles"] == {P: {"reason": REASON}}  # index-sourced only
    assert out["sweeps_adopted"]["dropped_arms"] == {"S-X": {ARM_RR: {"profile": P, "reason": REASON}}}
    cfg = validate_config({k: v for k, v in out.items() if k in ("unsupported_profiles", "sweeps_adopted")})
    assert cfg["unsupported_profiles"] == {P: {"reason": REASON}}
    with pytest.raises(ConfigError, match="llm"):
        validate_config({"unsupported_profiles": {"llm-qwen3.8-27b": {"reason": "x"}}})
    with pytest.raises(ConfigError, match="nope"):
        validate_config({"unsupported_profiles": {"nope": {"reason": "x"}}})
    bare = R.emit_config(S.load(f), {"sweeps": st["sweeps"], "adopted": st.get("adopted")}, {"schema": "x"})
    assert "unsupported_profiles" not in bare
    st2 = json.loads(json.dumps(st))
    st2["sweeps"]["S-X"].pop("dropped")
    assert "dropped_arms" not in R.emit_config(S.load(f), st2, {"schema": "x"})["sweeps_adopted"]


def test_b10_release_lists_dropped_blocked_and_marks(idx, tmp_path, monkeypatch):
    from index_helpers import run

    from paperparse_ext.index import release as RL
    _mark(monkeypatch, MARK)
    force(monkeypatch, by_values({}))
    SR.drive(idx, sweeps_file=_file(tmp_path, [SX, SDEF]), where="L", judge="off", check_preflight=False)
    rc, rep, err = run("run", "release", "--index", idx)
    assert rc in (0, 1), (rep, err[-1500:])
    rel = json.loads((idx / "release.json").read_text())
    assert rel["sweeps"]["dropped_arms"] == {"S-X": {ARM_RR: {"profile": P, "reason": REASON}}}
    assert rel["sweeps"]["blocked"] == {"S-D": f"default arm needs profile {P} (unsupported: {REASON})"}
    assert rel["sweeps"]["unsupported_profiles"] == MARK
    md = (idx / "reports" / "release.md").read_text()
    assert f"arm {ARM_RR} dropped (profile {P} unsupported: {REASON})" in md and "sweep S-D: blocked" in md
    # a build without own sweeps (a --sample-of build): from index.json
    cfg = {"sweeps_adopted": {"values": {}, "dropped_arms": {"S-X": {ARM_RR: {"profile": P, "reason": REASON}}}},
           "unsupported_profiles": {P: {"reason": REASON}}}
    other = tmp_path / "other"
    other.mkdir()
    got = RL.sweeps_record(other, cfg)
    assert got["dropped_arms"] == cfg["sweeps_adopted"]["dropped_arms"] and got["blocked"] == {}
    assert got["unsupported_profiles"] == {P: {"reason": REASON, "source": "index.json"}}
    assert RL.sweeps_record(other, {}) is None


def test_a_two_pass_sweep_keeps_pass_one_dropped_arms(idx, tmp_path, monkeypatch):
    """Review nit: S-F2 (passes 2) keeps pass 1's ``dropped`` in its final record."""
    _mark(monkeypatch, MARK)
    force(monkeypatch, by_values({"S-X": [{"agg": "sum3"}]}))
    SR.drive(idx, sweeps_file=_file(tmp_path, [dict(SX, passes=2)]), where="L", judge="off", check_preflight=False)
    rec = S.load_state(idx)["sweeps"]["S-X"]
    assert rec["status"] == "adopted" and len(rec["passes"]) == 2, rec
    assert rec["dropped"][ARM_RR] == {"profile": P, "reason": REASON}
    assert rec["not_applicable"][ARM_RR] == f"not applicable (profile {P} unsupported: {REASON})"
