"""PKG-20261127-186 review (C-rules PKG-186): stable state from preceding sweeps only, failed arms, S-N on the
effective vector set and its full grid, visit 2, S-H unattended, judging, currency, re-check, disk estimate,
selection per candidate, the shared rerank pool, one execution helper, emit-config, the deviation rulings, the
nits and the named test gaps."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from paperparse_ext.corpus import search as search_mod
from paperparse_ext.findbench import gates as G
from paperparse_ext.findbench import sweep as S
from paperparse_ext.findbench import sweep_report as R
from paperparse_ext.findbench import sweep_run as SR
from test_findbench_sweep import ARMS, QS, SA, SPLIT, SW, _ev, _file, _table, idx, q  # noqa: F401


@pytest.fixture(autouse=True)
def _plenty_of_disk(monkeypatch):
    """The disk preflight never reads the real filesystem in tests (its refusal path is tested explicitly)."""
    monkeypatch.setattr(SR, "free_bytes", lambda root: 1 << 50)


M = "qwen3-embedding-0.6b"
SPP = dict(SA, id="S-P", title="pool", params={"pool": [50, 100, 400]}, default={"pool": 100},
           sets={"primary": ["qs-g"], "must_not_lose": []}, primary_metric="primary_ndcg@10", resweep_on_full=True)


def _match(a, want):
    return all(S._canon(a["values"].get(k)) == S._canon(v) for k, v in want.items())


def force(monkeypatch, choose):
    """``select`` picks ``choose(sweep, arms)`` (an arm or None = default): the state machinery under test, not the
    statistics (those are tested on constructed scores)."""
    def fake_select(sweep, ev, arms):
        d = next(a for a in arms if a.get("default"))
        w = choose(sweep, arms)
        base = {"default": d["name"], "metric": sweep["primary_metric"], "table": [], "skipped": [], "branch": "gain"}
        if w is None or w is d:
            return {**base, "status": "default", "winner": d["name"], "why": "forced default"}
        return {**base, "status": "selected", "winner": w["name"], "gain": 0.1, "interval": [0.05, 0.15],
                "why": "forced"}
    monkeypatch.setattr(S, "select", fake_select)
    monkeypatch.setattr(S, "confirm", lambda sweep, sel, ev: {
        "status": "adopted" if sel["status"] == "selected" else "default kept", "confirmation": "confirmed",
        "held_out": None, "why": sel["why"]})


def by_values(table):
    def choose(sweep, arms):
        for want in table.get(sweep["id"]) or []:
            hit = next((a for a in arms if not a.get("default") and _match(a, want)), None)
            if hit:
                return hit
        return None
    return choose


def _lines(idx, name):
    p = idx / S.RUNS_DIR / f"{name}.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.is_file() else []


def _mt(idx):
    return {p.name: p.stat().st_mtime_ns for p in (idx / S.RUNS_DIR).glob("*.jsonl")}


# --- 1. base / key from preceding sweeps only ---------------------------------------------------------

def test_resume_after_a_real_adoption_is_stable_over_four_drives(idx, tmp_path, monkeypatch):
    force(monkeypatch, by_values({"S-A": [{"agg": "sum3"}], "S-P": [{"pool": 400}]}))
    f = _file(tmp_path, [SA, SPP])
    seen = []
    for i in range(4):
        code, out = SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
        st = S.load_state(idx)
        assert out["statuses"] == {"S-A": "adopted", "S-P": "adopted"}, (i, out)
        assert st["sweeps"]["S-A"]["adopted_values"] == {"agg": "sum3"}
        assert st["sweeps"]["S-P"]["adopted_values"] == {"pool": 400}
        assert st["adopted"]["values"] == {"agg": "sum3", "pool": 400}
        seen.append(({k: v["key"] for k, v in st["sweeps"].items()}, _mt(idx)))
    assert seen[1] == seen[2] == seen[3] and seen[0][0] == seen[1][0]  # no re-run, same keys
    # S-A's own arms never carry its adoption; S-P's arms carry S-A's (a preceding sweep)
    assert _lines(idx, "S-A:agg=max")[0]["params"]["agg"] == "max"
    assert _lines(idx, "S-P:pool=100")[0]["params"]["agg"] == "sum3"


# --- 2. failed arms; kill mid-arm ---------------------------------------------------------------------

def test_a_failed_selectable_arm_fails_the_sweep_and_is_retried(idx, tmp_path, monkeypatch):
    real = search_mod.search

    def flaky(store, text, **kw):
        if (kw.get("params") or {}).get("agg") == "sum3":
            raise RuntimeError("boom")
        return real(store, text, **kw)
    monkeypatch.setattr(search_mod, "search", flaky)
    f = _file(tmp_path, [SA])
    code, out = SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    st = S.load_state(idx)["sweeps"]["S-A"]
    assert code == S.EXIT_FAILED and st["status"] == "failed" and "S-A:agg=sum3" in st["why"]
    kept = (idx / S.RUNS_DIR / "S-A:agg=max.jsonl").read_bytes()
    monkeypatch.setattr(search_mod, "search", real)
    code, out = SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    assert code == S.EXIT_OK and S.load_state(idx)["sweeps"]["S-A"]["status"] in S.FINAL
    assert (idx / S.RUNS_DIR / "S-A:agg=max.jsonl").read_bytes() == kept  # its lines were kept


def test_a_kill_mid_arm_resumes_from_the_lines_written(idx, tmp_path, monkeypatch):
    real = search_mod.search
    calls = {"n": 0}

    def killed(store, text, **kw):
        calls["n"] += 1
        if calls["n"] == 5:
            raise SystemExit("killed")
        return real(store, text, **kw)
    monkeypatch.setattr(search_mod, "search", killed)
    f = _file(tmp_path, [SA])
    with pytest.raises(SystemExit):
        SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    part = (idx / S.RUNS_DIR / "S-A:agg=max.jsonl").read_text()
    assert 0 < len(part.splitlines()) < 30
    monkeypatch.setattr(search_mod, "search", real)
    code, _ = SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    full = (idx / S.RUNS_DIR / "S-A:agg=max.jsonl").read_text()
    assert code == S.EXIT_OK and full.startswith(part) and len(full.splitlines()) > len(part.splitlines())


# --- 3 / 4. S-N ----------------------------------------------------------------------------------------

SN = {"id": "S-N", "title": "ann", "kind": "first_stage", "rule": "first_stage",
      "params": {"ann.type": ["hnsw"], "ann.hnsw.M": [16, 32], "ann.hnsw.efConstruction": [200],
                 "ann.hnsw.efSearch": [64, 128]},
      "default": {"ann.type": "hnsw", "ann.hnsw.M": 32, "ann.hnsw.efConstruction": 200, "ann.hnsw.efSearch": 64},
      "joint": False, "sets": {"primary": [], "must_not_lose": []}, "primary_metric": "ann_recall@100",
      "secondary": [], "min_gain": 0, "tiebreak": [], "needs": "rebuild:ann", "where": "L", "depends_on": [],
      "resweep_on_full": True}


def _dense_index(idx, monkeypatch, extra_values=None):
    from ann_helpers import clustered, records, write_vectors
    write_vectors(idx / "vectors" / M, records(300), clustered(300, 1024, seed=2, clusters=8), model_id=M)
    cfg = json.loads((idx / "index.json").read_text())
    cfg["sweeps_adopted"] = {"values": {"embedder": M, "lists.chunk-dense": True, **(extra_values or {})},
                             "params": {}}
    (idx / "index.json").write_text(json.dumps(cfg))
    monkeypatch.setattr(SR, "_stage_current", lambda root, name: True)


def _row(key, ef, r100, p95):
    return {"type": "hnsw", "key": key, "ef_search": ef, "nprobe": None, "rescore": None, "recall_at_10": 0.99,
            "recall_at_100": r100, "p95_ms": p95, "rank_ms": p95}


def test_s_n_uses_the_whole_grid_on_the_adopted_vector_set(idx, tmp_path, monkeypatch):
    _dense_index(idx, monkeypatch)
    f = _file(tmp_path, [SN])
    code, out = SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False, rounds=1)
    st = S.load_state(idx)["sweeps"]["S-N"]
    assert st["status"] == "pending" and "4 of 4 missing" in st["why"]
    d = idx / "ann" / M
    d.mkdir(parents=True)
    rows = [_row("M16-efc200", 64, 0.97, 3.0), _row("M16-efc200", 128, 0.99, 4.0), _row("M32-efc200", 64, 0.99, 2.0)]
    (d / "recall.sn.json").write_text(json.dumps({"rows": rows}))
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False, rounds=1)
    assert "1 of 4 missing" in S.load_state(idx)["sweeps"]["S-N"]["why"]  # every combination, not one per type
    rows += [_row("M32-efc200", 128, 0.995, 2.5), _row("M48-efc400", 64, 0.999, 0.1)]  # the last: outside the grid
    (d / "recall.sn.json").write_text(json.dumps({"rows": rows}))
    code, out = SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False, rounds=1)
    st = S.load_state(idx)["sweeps"]["S-N"]
    assert st["status"] == "adopted" and st["adopted_arm"] == "hnsw/M32-efc200" and len(st["table"]) == 4
    assert st["adopted_values"] == {"ann.type": "hnsw", "ann.hnsw.M": 32, "ann.hnsw.efConstruction": 200,
                                    "ann.hnsw.efSearch": 64, "first_stage": "hnsw"}
    assert st["adopted_params"] == {"ann_key": "M32-efc200", "ef_search": 64}


def test_s_n_on_a_derived_vector_set_waits_for_its_recall_table(idx, tmp_path, monkeypatch):
    """PKG-188 (R7) replaced the PKG-186 "blocked" outcome: the derived set's first stage is built (derive, then
    ann with its width); the full check is in test_findbench_sweep_unsupported.py (A7)."""
    _dense_index(idx, monkeypatch, {"dims": 256})
    SR.drive(idx, sweeps_file=_file(tmp_path, [SN]), where="L", judge="off", check_preflight=False, rounds=1)
    st = S.load_state(idx)["sweeps"]["S-N"]
    assert st["status"] == "pending" and f"vectors/{M}@256" in st["why"] and "4 of 4 missing" in st["why"]


def test_ann_tuning_is_dropped_when_a_later_sweep_changes_first_stage_or_vector_set():
    base = {"name": "b", "lists": ["chunk-bm25", "chunk-dense"], "mode": "hybrid", "embedder": M,
            "first_stage": "hnsw", "params": {"ann_key": "M32-efc200", "ef_search": 64, "rescore": 500}}
    se = {"id": "S-E", "params": {"dims": [256, "native"]}, "default": {"dims": "native"},
          "base": {"first_stage": "exact"}}
    arms = S.expand(se, {})
    v, _ = S.make_variant(se, arms[0], base, {M: 1024})
    assert "ann_key" not in v["params"] and "ef_search" not in v["params"] and v["params"]["rescore"] == 500
    sa = {"id": "S-A", "params": {"agg": ["max", "sum3"]}, "default": {"agg": "max"}}
    v, _ = S.make_variant(sa, S.expand(sa, {})[1], base, {M: 1024})
    assert v["params"]["ann_key"] == "M32-efc200" and v["params"]["ef_search"] == 64  # same stage and set: kept
    sd = {"id": "S-D", "params": {"dims": [256, "native"]}, "default": {"dims": "native"}}
    v, _ = S.make_variant(sd, S.expand(sd, {})[1], base, {M: 1024})
    assert v["vector_form"]["dims"] == 256 and "ann_key" not in v["params"]  # another vector set


def test_nlist_is_clamped_on_a_small_set():
    g, clamped = SR._ann_grid({"params": {"ann.ivfpq.nlist": [4096, 16384, 65536], "ann.ivfpq.m": [64]}}, 5000)
    assert max(g["ivfpq"]["nlist"]) <= 512 and clamped["ann.ivfpq.nlist"]["rows"] == 5000
    assert SR._ann_grid({"params": {"ann.ivfpq.nlist": [16384]}}, 8_000_000)[0]["ivfpq"]["nlist"] == [16384]


# --- 5. visit 2 ---------------------------------------------------------------------------------------

def test_visit_two_starts_from_the_emitted_state_and_reduced_grids(idx, tmp_path, monkeypatch):
    force(monkeypatch, by_values({"S-A": [{"agg": "sum3"}], "S-P": [{"pool": 400}]}))
    f = _file(tmp_path, [SA, SPP])
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    cfg, state = S.load(f), S.load_state(idx)
    out = R.emit_config(cfg, state, json.loads((idx / "index.json").read_text()))
    assert out["sweeps_adopted"]["values"] == {"agg": "sum3", "pool": 400}
    assert out["resweep"] == {"S-P": {"pool": [100, 400]}}
    # the full build: index.json from emit-config, no sweep state yet
    import shutil
    full = tmp_path / "full"
    shutil.copytree(idx, full, symlinks=True)
    shutil.rmtree(full / "bench" / "sweeps")
    (full / "index.json").write_text(json.dumps(out))
    force(monkeypatch, by_values({}))
    from index_helpers import run
    rc, res, err = run("run", "sweeps", "--index", full, "--where", "L", "--only", "S-P", "--judge", "off",
                       "--sweeps-file", f)
    st = S.load_state(full)
    assert rc == 0 and st["sweeps"]["S-P"]["arms"] == ["S-P:pool=400", "S-P:pool=100"], (res, err[-800:])
    assert st["start"]["values"] == {"agg": "sum3", "pool": 400}
    assert _lines(full, "S-P:pool=400")[0]["params"]["agg"] == "sum3"  # base = the emitted state


def test_s_n_full_build_grid_crosses_the_rescore_depth_within_the_ann_bound():
    cfg = S.load(Path(__file__).resolve().parents[1] / S.DEFAULT_FILE)
    sn = next(s for s in cfg["sweeps"] if s["id"] == "S-N")
    state = {"sweeps": {s["id"]: {"status": "default kept"} for s in cfg["sweeps"]},
             "adopted": {"values": {"ann.type": "hnsw", "ann.hnsw.M": 32, "ann.hnsw.efConstruction": 200,
                                    "ann.hnsw.efSearch": 128}}}
    out = R.emit_config(cfg, state, {"schema": "x"}, base={"lists": [], "params": {}})
    rs = out["resweep"]["S-N"]
    assert rs["ann.rescore"] == [200, 500, 1000] and rs["ann.hnsw.M"] == [16, 32, 48] and rs["ann.type"] == ["hnsw"]
    grid, _ = SR._ann_grid({"params": rs}, 8_000_000)
    assert 0 < len(SR._combos(grid, ["hnsw"])) <= 64 and grid["rescore"] == [200, 500, 1000]


# --- 6. S-H unattended ---------------------------------------------------------------------------------

def test_header_llm_queues_ctx_then_embed_and_next_prints_the_command(tmp_path, monkeypatch):
    sv = SR.Services(tmp_path, where="S", status_fn=lambda p: [{"up": True, "url": f"http://127.0.0.1:1/{p}"}])
    monkeypatch.setattr(SR.Services, "llm_profile", lambda self: "llm-qwen3.8-27b")
    monkeypatch.setattr(SR, "_stage_current", lambda root, name: False)
    v = {"name": "x", "lists": ["chunk-dense"], "embedder": M, "text_form": "hdr_llm"}
    needs = SR.prerequisites(tmp_path, v, sv, ["q"], sweep_where="S")
    kinds = [b["kind"] for n in needs for b in n.build or []]
    assert kinds == ["ctx", "embed"] and needs[0].build[1]["text_form"] == "hdr_llm"
    assert "run ctx" in needs[0].command and "--text-form hdr_llm" in needs[0].command
    assert SR._build_runnable(needs[0].build[0], sv, tmp_path)[0] is True
    assert SR._build_runnable(needs[0].build[1], sv, tmp_path) == (False, "needs run ctx first (its sentences)")
    st = {"sweeps": {"S-H": {"status": "pending", "servers": ["embed-qwen3-0.6b"], "servers_up": ["embed-qwen3-0.6b"],
                             "commands": ["paperparse-index run ctx --index X && paperparse-index run embed ..."]}}}
    assert SR.next_server(st, ["S-H"]).startswith("S-H: paperparse-index run ctx")
    st["sweeps"]["S-H"]["servers_up"] = []
    assert SR.next_server(st, ["S-H"]) == "S-H: scripts/serve-model.sh embed-qwen3-0.6b start"


# --- 7 / 8. judging and currency ----------------------------------------------------------------------

def test_a_server_run_requires_the_judge_and_a_missing_judge_is_never_final(idx, tmp_path, monkeypatch):
    assert SR.default_judge("S") == "require" and SR.default_judge("L") == "auto"
    monkeypatch.setattr(SR, "TEST_SERVICES", {"status_fn": lambda p: []})
    code, out = SR.drive(idx, sweeps_file=_file(tmp_path, [SA]), where="S", check_preflight=False)
    st = S.load_state(idx)["sweeps"]["S-A"]
    assert code == S.EXIT_PENDING and st["status"] == "pending" and "judge" in st["why"]
    sel = {"status": "not decided", "why": "not decided: judged coverage of the compared pools 80 % < 100 %"}
    assert SR._not_final_judge({"status": "default kept"}, sel, "gold", None)["status"] == "pending"
    assert SR._not_final_judge({"status": "default kept"}, sel, "judged", {"errors": 3})["status"] == "pending"
    assert SR._not_final_judge({"status": "default kept"}, sel, "judged", {"errors": 0})["status"] == "default kept"


def test_new_judgments_or_another_judge_mode_reevaluate_a_final_sweep(idx, tmp_path):
    f = _file(tmp_path, [SA])
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    k1 = S.load_state(idx)["sweeps"]["S-A"]["key"]
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    assert S.load_state(idx)["sweeps"]["S-A"]["key"] == k1
    with (idx / "bench" / "judgments.jsonl").open("a") as fh:  # another sweep's pair: this key is unchanged
        fh.write(json.dumps({"qid": "x", "chunk_id": "y", "grade": 1}) + "\n")
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    assert S.load_state(idx)["sweeps"]["S-A"]["key"] == k1
    line = next(x for x in _lines(idx, "S-A:agg=max") if x["hits"])
    with (idx / "bench" / "judgments.jsonl").open("a") as fh:  # one of its pooled pairs: the key changes
        fh.write(json.dumps({"qid": line["qid"], "chunk_id": line["hits"][0]["chunk_id"], "grade": 1}) + "\n")
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    assert S.load_state(idx)["sweeps"]["S-A"]["key"] != k1


# --- 9. re-check ------------------------------------------------------------------------------------

def test_recheck_flip_reevaluates_dependents_once_and_is_keyed_by_the_final_state(idx, tmp_path, monkeypatch):
    def choose(sweep, arms):
        if sweep["id"] == "S-A":  # the interaction: under pool 400 another aggregation wins
            pool = next(a for a in arms if a.get("default"))["variant"]["pool"]
            want = {"agg": "mean3"} if pool == 400 else {"agg": "sum3"}
            return next((a for a in arms if _match(a, want) and not a.get("default")), None)
        return next((a for a in arms if _match(a, {"pool": 400}) and not a.get("default")), None)
    force(monkeypatch, choose)
    sa3 = dict(SA, recheck=True, params={"agg": ["max", "sum3", "mean3"]})
    f = _file(tmp_path, [sa3, SPP])
    code, out = SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    st = S.load_state(idx)
    assert st["sweeps"]["S-A"]["adopted_values"] == {"agg": "mean3"} and "winner changed" in st["sweeps"]["S-A"][
        "interaction"]
    assert st["recheck"]["sweeps"]["S-A"]["interaction"] == "winner changed"
    assert _lines(idx, "S-P:pool=100")[0]["params"]["agg"] == "mean3"  # S-P re-evaluated in the same run
    rk = st["recheck"]["key"]
    assert st["recheck"]["done"] and rk
    mt = _mt(idx)
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    st2 = S.load_state(idx)
    assert st2["recheck"]["key"] == rk and _mt(idx) == mt and st2["sweeps"]["S-A"]["adopted_values"] == {"agg": "mean3"}


def test_recheck_never_replaces_an_adoption_by_a_record_without_values(idx, tmp_path, monkeypatch):
    def choose(sweep, arms):
        if sweep["id"] == "S-A":
            pool = next(a for a in arms if a.get("default"))["variant"]["pool"]
            return None if pool == 400 else next(a for a in arms if _match(a, {"agg": "sum3"}))
        return next((a for a in arms if _match(a, {"pool": 400}) and not a.get("default")), None)
    force(monkeypatch, choose)
    SR.drive(idx, sweeps_file=_file(tmp_path, [dict(SA, recheck=True), SPP]), where="L", judge="off",
             check_preflight=False)
    st = S.load_state(idx)
    assert st["sweeps"]["S-A"]["adopted_values"] == {"agg": "sum3"}
    assert "never replaced" in st["recheck"]["sweeps"]["S-A"]["interaction"]


# --- two passes (S-F2) --------------------------------------------------------------------------------

def test_two_pass_sweep_runs_its_second_pass_around_the_first_winner(idx, tmp_path, monkeypatch):
    force(monkeypatch, by_values({"S-F2": [{"agg": "sum3", "pool": 100}, {"agg": "sum3", "pool": 400}]}))
    sf2 = dict(SA, id="S-F2", passes=2, params={"agg": ["max", "sum3"], "pool": [100, 400]},
               default={"agg": "max", "pool": 100})
    SR.drive(idx, sweeps_file=_file(tmp_path, [sf2]), where="L", judge="off", check_preflight=False)
    st = S.load_state(idx)["sweeps"]["S-F2"]
    assert st["adopted_values"] == {"agg": "sum3", "pool": 400} and len(st["passes"]) == 2
    assert st["passes"][0]["adopted_arm"] == "S-F2:agg=sum3,pool=100"


# --- 11. disk ------------------------------------------------------------------------------------------

def test_disk_estimate_counts_each_expanded_form_minus_what_exists(tmp_path):
    from ann_helpers import clustered, records, write_vectors
    write_vectors(tmp_path / "vectors" / M, records(1000), clustered(1000, 1024, seed=1, clusters=4), model_id=M)
    se = {"id": "S-E", "params": {"embedder": [M], "dims": [256, 512, "native"], "precision": ["float16", "int8"]},
          "default": {"embedder": M, "dims": "native", "precision": "float16"}, "joint": True}
    want = 1000 * 2 * (256 + 512 + 256 + 512 + 1024)  # @256, @512, @256.i8, @512.i8, .i8 (native float16 exists)
    assert SR._disk_estimate(tmp_path, [se]) == want
    (tmp_path / "vectors" / f"{M}@256").mkdir()
    assert SR._disk_estimate(tmp_path, [se]) == want - 1000 * 2 * 256


# --- 12. selection per candidate ----------------------------------------------------------------------

def test_a_tied_preferred_arm_with_incomplete_coverage_is_skipped_for_the_next(monkeypatch):
    sw = dict(SW, tiebreak=[{"x": "b"}, {"x": "a"}], sets={"primary": ["qs-g"], "must_not_lose": ["qs-zz"]})
    ev = _ev(_table({"D": 0.0, "A": 0.10, "B": 0.10}, noise={"A": 0.02, "B": -0.02}))
    ev.coverage = {v: {x["qid"]: (v != "B") for x in QS} for v in ("D", "A", "B")}
    sel = S.select(sw, ev, ARMS)
    assert sel["winner"] == "A" and sel["skipped"][0]["arm"] == "B" and "coverage" in sel["skipped"][0]["why"]
    assert sel["must_not_lose_empty"] == ["qs-zz/primary_ndcg@10"]  # reported, never a silent pass


def test_noninferior_uses_its_declared_stage_latency():
    sw = dict(SW, rule="noninferior", primary_metric="ref_agree@50", max_loss=1, p95_stage="fts")
    ev = _ev({a: {x["qid"]: {"ref_agree@50": 1.0} for x in QS} for a in ("D", "A", "B")})
    ev.ops = {"D": {"latency": {"total": {"p95": 50.0}, "fts": {"p95": 40.0}}},
              "A": {"latency": {"total": {"p95": 5.0}, "fts": {"p95": 30.0}}},
              "B": {"latency": {"total": {"p95": 60.0}, "fts": {"p95": 2.0}}}}
    assert S.select(sw, ev, ARMS)["winner"] == "B"


def test_held_out_side_below_ten_units_leaves_the_choice_unconfirmed():
    few = {x["qid"]: ("tuning" if x["qid"].startswith("qs-g") and int(x["qid"].rsplit("-", 1)[1]) < 60 else
                      ("held_out" if x["qid"] in {f"qs-g-{i}" for i in range(60, 65)} else "excluded")) for x in QS}
    ev = _ev(_table({"D": 0.0, "A": 0.10, "B": 0.0}, noise={"A": 0.01}), few)
    sel = S.select(SW, ev, ARMS)
    ad = S.confirm(SW, sel, ev)
    assert sel["status"] == "selected" and ad["status"] == "adopted"
    assert ad["confirmation"] == "not confirmed (too few held-out units)"


# --- 13. the shared rerank pool -----------------------------------------------------------------------

def test_rerank_adoption_keeps_the_candidate_pool_of_s_p():
    base = {"name": "b", "lists": ["chunk-bm25"], "mode": "bm25", "pool": 400}
    sr = {"id": "S-R", "params": {"rerank_model": ["none", "qwen3-reranker-4b"], "rerank_pool": [20, 50, 200]},
          "default": {"rerank_model": "none", "rerank_pool": 50}, "joint": True}
    arm = next(a for a in S.expand(sr, {}) if _match(a, {"rerank_model": "qwen3-reranker-4b", "rerank_pool": 50}))
    v, _ = S.make_variant(sr, arm, base)
    assert v["pool"] == 400 and v["rerank"]["pool"] == 50  # never below S-P's pool
    rec = SR._finish({}, {"winner": arm["name"]}, {"status": "adopted"}, [dict(arm, variant=v)], "judged", sr)
    after = SR.apply_values({**base, "pool": 100}, rec["adopted_values"], None, None)
    assert rec["adopted_values"]["pool"] == 400 and after["pool"] == 400 and after["rerank"]["pool"] == 50
    small = SR.apply_values({**base, "pool": 25}, {"rerank_model": "qwen3-reranker-4b", "rerank_pool": 50}, None, None)
    assert small["pool"] == 50


# --- 14. one execution helper; tokenizer over chunk variant ------------------------------------------

def test_graph_sweep_runs_through_the_shared_helper(idx, tmp_path, monkeypatch):
    calls = []
    real = SR._execute

    def spy(ctx, variants):
        calls.append([v["name"] for v in variants])
        return real(ctx, variants)
    monkeypatch.setattr(SR, "_execute", spy)
    sx = dict(SA, id="S-X", kind="graph", rule="graph", params={"graph.enabled": [True, False]},
              default={"graph.enabled": True}, primary_metric="graph_recall@100")
    SR.drive(idx, sweeps_file=_file(tmp_path, [SA, sx]), where="L", judge="off", check_preflight=False)
    assert ["S-X:base"] in calls and any("S-A:agg=max" in c for c in calls)


def test_tokenizer_over_a_chunk_variant_is_blocked_by_name():
    base = {"name": "b", "lists": ["chunk-bm25"], "mode": "bm25", "chunk_variant": "c200-o0"}
    sb3 = {"id": "S-B3", "params": {"tokenizer": ["unicode61 remove_diacritics 2",
                                                  "porter unicode61 remove_diacritics 2"]},
           "default": {"tokenizer": "unicode61 remove_diacritics 2"}}
    v, why = S.make_variant(sb3, S.expand(sb3, {})[1], base)
    assert v is None and "cannot be composed" in why and "c200-o0" in why


# --- 15. emit-config -----------------------------------------------------------------------------------

def test_emit_config_refuses_while_incomplete_and_resolves_base_defaults():
    st = {"id": "S-T", "title": "t", "params": {"lists.row-bm25": [True, False]}, "default": {"lists.row-bm25": "@base"},
          "sets": {"primary": []}, "primary_metric": "primary_ndcg@10", "min_gain": 3}
    cfg = {"sha256": "x", "sweeps": [st]}
    with pytest.raises(ValueError, match="not final"):
        R.emit_config(cfg, {"sweeps": {"S-T": {"status": "pending"}}}, {"a": "{{sweep:lists.row-bm25}}"})
    out = R.emit_config(cfg, {"sweeps": {"S-T": {"status": "pending"}}}, {"a": "{{sweep:lists.row-bm25}}"},
                        base={"lists": ["chunk-bm25", "row-bm25"]}, allow_incomplete=True)
    assert out["a"] is True
    with pytest.raises(ValueError, match="@base"):
        R.emit_config(cfg, {"sweeps": {"S-T": {"status": "default kept"}}}, {"a": "{{sweep:lists.row-bm25}}"})


# --- deviation rulings -----------------------------------------------------------------------------------

def test_header_second_branch_cuts_fail20_with_a_paired_interval():
    qs = [q(i, "qs-q") for i in range(80)]
    split = {x["qid"]: ("tuning" if i % 2 == 0 else "held_out") for i, x in enumerate(qs)}
    sc = {"D": {}, "A": {}}
    for i, x in enumerate(qs):
        wob = 0.01 if (i // 2) % 2 else -0.01
        sc["D"][x["qid"]] = {"primary_ndcg@10": 0.4, "fail@20": 0.5}
        sc["A"][x["qid"]] = {"primary_ndcg@10": 0.4 + wob, "fail@20": 0.2 + wob}
    ev = G.Evidence(scored=sc, qmap={x["qid"]: x for x in qs}, units={x["qid"]: x["qid"] for x in qs},
                    counts={"qs-q": True}, ops={})
    ev.split = split
    sh = dict(SW, params={"x": ["d", "a"]}, default={"x": "d"}, min_gain=3, sets={"primary": ["qs-q"]},
              alt_branch={"metric": "fail@20", "sets": ["qs-q"], "min_relative_cut": 0.2})
    sel = S.select(sh, ev, ARMS[:2])
    assert sel["status"] == "selected" and sel["branch"] == "alt" and sel["alt"]["cut"] == pytest.approx(0.6, abs=0.02)
    ad = S.confirm(sh, sel, ev)
    assert ad["status"] == "adopted" and ad["held_out"]["metric"] == "fail@20"
    assert S.select(dict(sh, alt_branch=None), ev, ARMS[:2])["status"] == "default"  # one branch only: not enough


def test_record_type_switches_use_their_keep_gate_metric():
    qs = QS
    sc = {}
    for arm, (nd, r20) in {"D": (0.4, 0.5), "ADD": (0.3, 0.6), "RM": (0.4, 0.49)}.items():
        sc[arm] = {x["qid"]: {"primary_ndcg@10": nd + (0.01 if i % 2 else -0.01),
                              "paper_recall@20": r20 + (0.01 if (i // 2) % 2 else -0.01)} for i, x in enumerate(qs)}
    ev = _ev(sc)
    st = {"id": "S-T", "params": {"lists.card-bm25": [True, False], "lists.facet": [True, False]},
          "default": {"lists.card-bm25": False, "lists.facet": True}, "sets": {"primary": ["qs-g"]},
          "primary_metric": "primary_ndcg@10", "min_gain": 3, "tiebreak": [{"changed_to": False}],
          "param_metrics": {"lists.card-bm25": {"metric": "paper_recall@20", "sets": ["qs-c"], "min_gain": 3},
                            "lists.facet": {"metric": "paper_recall@20", "sets": ["qs-c"], "min_gain": 3}}}
    arms = [{"name": "D", "values": {"lists.card-bm25": False, "lists.facet": True}, "changed": [], "default": True,
             "selectable": True},
            {"name": "ADD", "values": {"lists.card-bm25": True, "lists.facet": True}, "changed": ["lists.card-bm25"],
             "default": False, "selectable": True},
            {"name": "RM", "values": {"lists.card-bm25": False, "lists.facet": False}, "changed": ["lists.facet"],
             "default": False, "selectable": True}]
    sel = S.select(st, ev, arms)
    # RM first (fewer record types): the facet list adds only 0.01 Recall@20 < its keep gate's 3 points: removed
    assert sel["winner"] == "RM" and sel["removal"] and sel["metric"] == "paper_recall@20"
    sel = S.select(dict(st, tiebreak=[]), ev, [arms[0], arms[1]])
    assert sel["winner"] == "ADD"  # +0.10 Recall@20 although record nDCG loses 0.10


def test_bm25_twin_must_not_lose_and_per_target_is_reported_not_swept():
    sc = {a: {x["qid"]: {"primary_ndcg@10": 0.4 + g + (0.01 if i % 2 else -0.01)} for i, x in enumerate(QS)}
          for a, g in {"D": 0.0, "A": 0.1, "B": 0.0, "D@bm25": 0.0, "A@bm25": -0.05, "B@bm25": 0.0}.items()}
    sb1 = dict(SW, twin={"variant": {"lists": ["chunk-bm25"]}, "points": 1})
    sel = S.select(sb1, _ev(sc), ARMS)
    assert sel["status"] == "default" and "bm25-only variant loses" in sel["skipped"][0]["why"]
    cfg = S.load(Path(__file__).resolve().parents[1] / S.DEFAULT_FILE)
    md = R.render_md(R.build(cfg, {"sweeps": {}}))
    assert '- not swept: query_template = ["per_target"]' in md


# --- nits ---------------------------------------------------------------------------------------------

def test_nits_missing_index_empty_bundle_strict_hosted_estimate(tmp_path):
    code, out = SR.drive(tmp_path / "nope")
    assert code == 3 and out["error"]["code"] == "not_found"
    (tmp_path / "x").mkdir()
    with pytest.raises(ValueError, match="nothing to bundle"):
        SR.bundle(tmp_path / "x", tmp_path / "b.tgz")
    cfg = S.load(Path(__file__).resolve().parents[1] / S.DEFAULT_FILE)
    assert SR.hosted_estimate(tmp_path / "x", cfg)["total_usd"] == 0.0
    with pytest.raises(ValueError, match="unreadable"):
        SR.hosted_estimate(tmp_path / "x", cfg, strict=True)


# --- test gaps: every knob changes the output, every default arm equals the base -------------------------

KNOBS = {"rrf_k": 10, "bm25_weights.title": 8, "bm25_k1": 2.0, "pool": 25, "agg": "sum3",
         "fusion": "convex_minmax", "list_weights.chunk-bm25": 0.5}


def test_each_knob_changes_the_output_and_each_default_arm_equals_the_base(idx):
    from paperparse_ext.corpus.db import open_db
    from paperparse_ext.findbench import ladder
    from paperparse_ext.findbench.run import run_variants
    store = open_db(idx / "corpus.sqlite")
    try:
        base, _ = SR.base_variant(idx, store, {})
        qs, _ = ladder.load_bench(idx)
        defaults = {"rrf_k": 60, "bm25_weights.title": 2, "bm25_k1": 1.2, "pool": 100, "agg": "max", "fusion": "rrf",
                    "list_weights.chunk-bm25": 1}
        sw = {"id": "S-K", "params": {k: [defaults[k], v] for k, v in KNOBS.items()}, "default": defaults}
        variants = [dict(base, name="base")]
        for a in S.expand(sw, {}):
            v, why = S.make_variant(sw, a, base)
            assert why is None
            variants.append(v)
        run_variants(store, qs, variants, idx / "kn")
    finally:
        store.close()

    def sig(name):
        return {x["qid"]: ([(h["chunk_id"], round(h["fused_score"] or 0, 9)) for h in x["hits"]], x["pool"])
                for x in (json.loads(y) for y in (idx / "kn" / f"{name}.jsonl").read_text().splitlines())}
    dname = S.arm_name("S-K", defaults, list(KNOBS))
    assert sig(dname) == sig("base")  # the default arm is the base, byte for byte in ranking and scores
    for k, v in KNOBS.items():
        name = S.arm_name("S-K", {**defaults, k: v}, list(KNOBS))
        assert sig(name) != sig(dname), k
