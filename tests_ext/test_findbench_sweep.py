"""PKG-20261127-186: expansion, selection, confirmation, hosted comparison arms, and the runner on the
fixture index (``--where L`` with every model endpoint unreachable, a misspelled knob, resume)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from paperparse_ext.findbench import gates as G
from paperparse_ext.findbench import sweep as S
from paperparse_ext.findbench import sweep_run as SR


@pytest.fixture(autouse=True)
def _plenty_of_disk(monkeypatch):
    """The disk preflight never reads the real filesystem in tests (its refusal path is tested explicitly)."""
    monkeypatch.setattr(SR, "free_bytes", lambda root: 1 << 50)



def _sweep(**kw):
    s = {"id": "S-Z", "title": "test", "kind": "search", "params": {"a": [1, 2, 3], "b": [1, 2, 3], "c": [1, 2, 3]},
         "joint": False, "default": {"a": 1, "b": 1, "c": 1}, "sets": {"primary": ["qs-g"], "must_not_lose": []},
         "primary_metric": "primary_ndcg@10", "secondary": [], "min_gain": 2, "tiebreak": [], "needs": "none",
         "where": "L", "depends_on": []}
    s.update(kw)
    return s


# --- expansion -----------------------------------------------------------------------------------

def test_coordinate_wise_and_joint_expansion_with_stable_names():
    arms = S.expand(_sweep())
    assert len(arms) == 7 and arms[0]["default"] and sum(a["default"] for a in arms) == 1
    assert [a["name"] for a in arms] == [a["name"] for a in S.expand(_sweep())]
    assert arms[0]["name"] == "S-Z:a=1,b=1,c=1" and "S-Z:a=1,b=3,c=1" in {a["name"] for a in arms}
    assert len(S.expand(_sweep(joint=True))) == 27
    # an adopted value (of an earlier sweep) is the reference of a later one
    state = {"adopted": {"values": {"b": 3}}}
    arms = S.expand(_sweep(), state)
    assert arms[0]["values"] == {"a": 1, "b": 3, "c": 1} and len(arms) == 7
    # constraints leave combinations out; never the default
    j = S.expand(_sweep(joint=True, constraints=[{"if": {"a": 1}, "then": {"b": [1]}}]))
    assert len(j) == 27 - 6 and all(not (a["values"]["a"] == 1 and a["values"]["b"] != 1) for a in j)


def test_adopted_values_reach_the_variants_of_later_sweeps():
    base = {"name": "base", "lists": ["chunk-bm25"], "mode": "bm25", "embedder": None}
    later = _sweep(params={"rrf_k": [30, 60]}, default={"rrf_k": 60})
    state = {"adopted": {"values": {"rrf_k": 30}}}
    arms = S.expand(later, state)
    v, why = S.make_variant(later, arms[0], base)
    assert why is None and v["params"] == {"rrf_k": 30}
    # bm25 weights by column, lists switched on, a tokenizer variant database
    s2 = _sweep(params={"bm25_weights.title": [2, 4], "lists.row-bm25": [False, True],
                        "tokenizer": ["unicode61 remove_diacritics 2", "porter unicode61 remove_diacritics 2"]},
                default={"bm25_weights.title": 2, "lists.row-bm25": False, "tokenizer": "unicode61 remove_diacritics 2"})
    arms = {a["name"]: a for a in S.expand(s2)}
    v, _ = S.make_variant(s2, arms["S-Z:bm25_weights.title=4,lists.row-bm25=false,tokenizer="
                                    "unicode61_remove_diacritics_2"], base)
    assert v["params"]["bm25_weights"] == {"title": 4}
    v, _ = S.make_variant(s2, next(a for a in arms.values() if a["values"]["lists.row-bm25"]), base)
    assert v["lists"] == ["chunk-bm25", "row-bm25"]
    v, _ = S.make_variant(s2, next(a for a in arms.values() if a["values"]["tokenizer"].startswith("porter")), base)
    assert v["db"] == "porter"


def test_rerank_arms_share_the_largest_pool_and_widths_above_native_do_not_apply():
    base = {"name": "base", "lists": ["chunk-bm25", "chunk-dense"], "mode": "hybrid",
            "embedder": "qwen3-embedding-0.6b"}
    sr = _sweep(params={"rerank_model": ["none", "qwen3-reranker-4b"], "rerank_pool": [20, 200]}, joint=True,
                default={"rerank_model": "none", "rerank_pool": 200})
    for a in S.expand(sr):
        v, _ = S.make_variant(sr, a, base)
        assert v["pool"] == 200  # R-0 included (C-rules PKG-179)
    se = _sweep(params={"embedder": ["qwen3-embedding-0.6b"], "dims": [512, 2048, "native"],
                        "precision": ["float16", "int8", "binary"]}, joint=True,
                default={"embedder": "qwen3-embedding-0.6b", "dims": "native", "precision": "float16"})
    got = {a["name"]: S.make_variant(se, a, base, {"qwen3-embedding-0.6b": 1024}) for a in S.expand(se)}
    assert all(v is None and "above" in why for n, (v, why) in got.items() if "dims=2048" in n)
    v, _ = got["S-Z:embedder=qwen3-embedding-0.6b,dims=512,precision=int8"]
    assert v["vector_form"] == {"dims": 512, "dtype": "int8"}
    v, _ = got["S-Z:embedder=qwen3-embedding-0.6b,dims=native,precision=binary"]
    assert v["first_stage"] == "binary" and v["params"]["rescore"] == 1000 and v["vector_form"] is None


def test_unknown_knob_is_reported():
    assert S.knob("rrf_kk") is None and S.unknown_knobs(_sweep(params={"rrf_kk": [1]}, default={"rrf_kk": 1})) == \
        ["rrf_kk"]
    for k in ("rrf_k", "bm25_weights.title", "list_weights.chunk-dense", "embedder", "tokenizer", "chunk.overlap",
              "ann.hnsw.M", "graph.hops", "rerank_doc_chars", "lists.facet", "kinds.section", "agg"):
        assert S.knob(k) is not None, k


# --- selection on constructed scores ----------------------------------------------------------------

def q(i, set_="qs-g", origin="human"):
    return {"qid": f"{set_}-{i}", "set": set_, "_sets": [set_], "type": "T2", "target": "passage",
            "origin": origin, "source": {"paper_ids": [f"P{set_}{i}"]}, "gold": {"paper_ids": []}}


QS = [q(i) for i in range(80)] + [q(i, "qs-c") for i in range(80)]
SPLIT = {x["qid"]: ("tuning" if int(x["qid"].rsplit("-", 1)[1]) % 2 == 0 else "held_out") for x in QS}


def _ev(scores: dict, split=SPLIT):
    ev = G.Evidence(scored=scores, qmap={x["qid"]: x for x in QS}, units={x["qid"]: x["qid"] for x in QS},
                    counts={"qs-g": True, "qs-c": True}, ops={})
    ev.split = split
    return ev


def _table(gains: dict, *, metric="primary_ndcg@10", noise=None, r20=None):
    """``{arm: gain}`` over a base of 0.4; ``noise``: ``{arm: amplitude}`` alternating per query."""
    out = {}
    for arm, g in gains.items():
        rows = {}
        for i, x in enumerate(QS):
            amp = (noise or {}).get(arm, 0.0)
            v = 0.4 + (g(x) if callable(g) else g) + (amp if i % 2 == 0 else -amp) * (1 if (i // 2) % 2 else -1)
            rows[x["qid"]] = {metric: v, "paper_recall@20": 0.5 + (r20 or {}).get(arm, 0.0)}
        out[arm] = rows
    return out


ARMS = [{"name": "D", "values": {"x": "d"}, "changed": [], "default": True, "selectable": True},
        {"name": "A", "values": {"x": "a"}, "changed": ["x"], "default": False, "selectable": True},
        {"name": "B", "values": {"x": "b"}, "changed": ["x"], "default": False, "selectable": True}]
SW = _sweep(params={"x": ["d", "a", "b"]}, default={"x": "d"},
            sets={"primary": ["qs-g"], "must_not_lose": [{"sets": ["qs-c"], "metric": "paper_recall@20"}]})


def test_a_clear_winner_is_selected_and_confirmed():
    ev = _ev(_table({"D": 0.0, "A": 0.10, "B": 0.0}, noise={"A": 0.01}))
    sel = S.select(SW, ev, ARMS)
    assert sel["status"] == "selected" and sel["winner"] == "A" and sel["gain"] == pytest.approx(0.10, abs=0.01)
    assert sel["interval"][0] > 0 and sel["n_units"] >= G.MIN_UNITS
    ad = S.confirm(SW, sel, ev)
    assert ad["status"] == "adopted" and ad["confirmation"] == "confirmed"


def test_tied_arms_go_to_the_tiebreak_order():
    sw = dict(SW, tiebreak=[{"x": "b"}, {"x": "a"}])
    ev = _ev(_table({"D": 0.0, "A": 0.10, "B": 0.10}, noise={"A": 0.02, "B": -0.02}))
    sel = S.select(sw, ev, ARMS)
    assert set(sel["candidates"]) == {"A", "B"} and sel["winner"] == "B"
    assert S.select(dict(SW, tiebreak=[{"x": "a"}]), ev, ARMS)["winner"] == "A"
    # the default among the tied arms always wins
    ev = _ev(_table({"D": 0.0, "A": 0.003, "B": 0.0}, noise={"A": 0.05}))
    sel = S.select(sw, ev, ARMS)
    assert sel["status"] == "default" and all(s["arm"] != "D" for s in sel["skipped"])


def test_a_gain_below_the_minimum_keeps_the_default():
    ev = _ev(_table({"D": 0.0, "A": 0.01, "B": 0.0}, noise={"A": 0.001}))
    sel = S.select(SW, ev, ARMS)  # min gain 2 points
    assert sel["status"] == "default" and sel["winner"] == "D" and "< 0.0200" in sel["skipped"][0]["why"]
    assert S.confirm(SW, sel, ev)["status"] == "default kept"


def test_a_winner_losing_on_a_must_not_lose_set_is_skipped():
    ev = _ev(_table({"D": 0.0, "A": 0.10, "B": 0.098}, noise={"A": 0.03, "B": -0.03}, r20={"A": -0.02}))
    sel = S.select(dict(SW, tiebreak=[{"x": "a"}, {"x": "b"}]), ev, ARMS)
    assert sel["winner"] == "B" and sel["skipped"][0]["arm"] == "A" and "must not lose" in sel["skipped"][0]["why"]


def test_confirmation_same_sign_and_half_else_not_confirmed_and_the_state_keeps_the_default():
    weak = _table({"D": 0.0, "A": lambda x: 0.10 if SPLIT[x["qid"]] == "tuning" else 0.03, "B": 0.0},
                  noise={"A": 0.01})
    ev = _ev(weak)
    sel = S.select(SW, ev, ARMS)
    ad = S.confirm(SW, sel, ev)
    assert sel["status"] == "selected" and ad["status"] == "not confirmed" and ad["confirmation"] == "rejected"
    opposite = _table({"D": 0.0, "A": lambda x: 0.10 if SPLIT[x["qid"]] == "tuning" else -0.05, "B": 0.0},
                      noise={"A": 0.01})
    assert S.confirm(SW, S.select(SW, _ev(opposite), ARMS), _ev(opposite))["status"] == "not confirmed"
    cfg = {"sweeps": [SW]}
    state = {"sweeps": {"S-Z": {"status": "not confirmed", "adopted_values": {"x": "a"}}}}
    SR._publish(cfg, state, {})
    assert state["adopted"]["values"] == {}  # the default stays
    state["sweeps"]["S-Z"]["status"] = "adopted"
    SR._publish(cfg, state, {})
    assert state["adopted"]["values"] == {"x": "a"}


def test_too_few_units_is_not_decided():
    few = {x["qid"]: ("tuning" if x["qid"] in {f"qs-g-{i}" for i in range(0, 20, 2)} else "held_out") for x in QS}
    sel = S.select(SW, _ev(_table({"D": 0.0, "A": 0.2, "B": 0.0}, noise={"A": 0.01}), few), ARMS)
    assert sel["status"] == "not decided" and "split unit" in sel["why"]


def test_hosted_comparison_arms_are_shown_and_never_selected():
    arms = ARMS + [{"name": "H", "values": {"x": "h"}, "changed": ["x"], "default": False, "selectable": False,
                    "comparison": True}]
    ev = _ev(_table({"D": 0.0, "A": 0.0, "B": 0.0, "H": 0.3}, noise={"H": 0.01}))
    sel = S.select(SW, ev, arms)
    assert sel["winner"] == "D" and any(r["arm"] == "H" and r["comparison"] for r in sel["table"])
    assert next(r for r in sel["table"] if r["arm"] == "H")["mean"] == pytest.approx(0.7)


def test_noninferior_rule_takes_the_cheapest_arm_above_the_floor():
    sw = dict(SW, rule="noninferior", primary_metric="ref_agree@50", max_loss=1, tiebreak=[{"x": "a"}, {"x": "b"}])
    sc = {}
    for arm, agree in (("D", 1.0), ("A", 0.995), ("B", 0.90)):
        sc[arm] = {x["qid"]: {"ref_agree@50": agree} for x in QS}
    ev = _ev(sc)
    ev.ops = {"D": {"latency": {"total": {"p95": 100.0}}}, "A": {"latency": {"total": {"p95": 40.0}}},
              "B": {"latency": {"total": {"p95": 10.0}}}}
    sel = S.select(sw, ev, ARMS)
    assert sel["winner"] == "A" and sel["status"] == "selected"  # B is faster but below the floor


# --- the runner on the fixture index -------------------------------------------------------------------

@pytest.fixture
def idx(tmp_path_factory, tmp_path, monkeypatch):
    from bench_helpers import bench_index, copy
    root = copy(bench_index(tmp_path_factory), tmp_path / "idx")
    man = json.loads((root / "bench" / "sets" / "manifest.json").read_text())
    for e in man["sets"].values():  # small fixture sets: let them count so the selection path runs
        e["counts"] = bool(e.get("n"))
    (root / "bench" / "sets" / "manifest.json").write_text(json.dumps(man))

    def boom(*a, **k):
        raise OSError("no model endpoint in this test")
    monkeypatch.setattr(SR, "TEST_SERVICES", {"status_fn": boom, "embed_transport": boom, "rerank_transport": boom,
                                              "judge_transport": boom})
    return root


def _file(tmp_path: Path, sweeps) -> Path:
    p = tmp_path / "sweeps.json"
    p.write_text(json.dumps({"schema": S.SCHEMA, "sweeps": sweeps}))
    return p


SA = {"id": "S-A", "title": "agg", "kind": "search", "params": {"agg": ["max", "sum3"]}, "joint": False,
      "default": {"agg": "max"}, "sets": {"primary": ["qs-c", "qs-l"], "must_not_lose": []},
      "primary_metric": "paper_recall@20", "secondary": ["p95"], "min_gain": 2, "tiebreak": [], "needs": "none",
      "where": "L", "depends_on": []}
SBAD = dict(SA, id="S-B9", title="typo", params={"rrf_kk": [10, 60]}, default={"rrf_kk": 60})
SS = dict(SA, id="S-R", title="rerank", params={"rerank_model": ["none", "qwen3-reranker-4b"]},
          default={"rerank_model": "none"}, where="S", needs="rerank:rerank-qwen3-4b")


def test_where_l_runs_with_endpoints_unreachable_and_leaves_server_sweeps_pending(idx, tmp_path):
    code, out = SR.drive(idx, sweeps_file=_file(tmp_path, [SBAD, SA, SS]), where="L", judge="auto",
                         check_preflight=False)
    st = S.load_state(idx)["sweeps"]
    assert st["S-B9"]["status"] == "blocked" and st["S-B9"]["why"] == "knob missing rrf_kk"
    assert st["S-A"]["status"] in S.FINAL and st["S-A"]["arms"] == ["S-A:agg=max", "S-A:agg=sum3"]
    assert st["S-A"]["judged"] is False  # no judge endpoint: gold-only, labelled
    assert st["S-R"]["status"] == "pending" and "where S" in st["S-R"]["why"]
    assert code == S.EXIT_PENDING and out["statuses"]["S-R"] == "pending"
    md = (idx / "reports" / "sweeps.md").read_text()
    assert "sweep file sha256:" in md and "## S-A" in md
    assert (idx / "bench" / "sets" / "split.json").is_file()


def test_resume_does_not_rerun_finished_work_and_the_state_is_atomic(idx, tmp_path):
    f = _file(tmp_path, [SA])
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    runs = idx / S.RUNS_DIR
    before = {p.name: p.stat().st_mtime_ns for p in runs.glob("*.jsonl")}
    assert before
    st1 = S.load_state(idx)["sweeps"]["S-A"]
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    assert "S-A: default kept (current; not re-run)" in (idx / "logs" / "sweeps.log").read_text() or \
        "(current; not re-run)" in (idx / "logs" / "sweeps.log").read_text()
    assert {p.name: p.stat().st_mtime_ns for p in runs.glob("*.jsonl")} == before
    # interrupted after the runs (state lost): the next run re-decides from the same lines, re-running nothing
    st = S.load_state(idx)
    st["sweeps"].pop("S-A")
    S.save_state(idx, st)
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    assert {p.name: p.stat().st_mtime_ns for p in runs.glob("*.jsonl")} == before
    assert S.load_state(idx)["sweeps"]["S-A"]["selection"]["table"] == st1["selection"]["table"]
    assert not [p for p in (idx / "bench" / "sweeps").iterdir() if ".tmp" in p.name]


def test_the_committed_sweep_file_where_l_on_the_fixture(idx):
    """The real ``configs/sweeps-85k.json`` with ``--where L``: every S sweep pending with its reason, L sweeps
    final or pending on an artefact, nothing failed, no model called (transports raise)."""
    from paperparse_ext.index.layout import repo_root
    code, out = SR.drive(idx, sweeps_file=repo_root() / S.DEFAULT_FILE, where="L", judge="auto",
                         check_preflight=False, only=["S-B1", "S-A", "S-E", "S-R"])
    st = S.load_state(idx)["sweeps"]
    assert st["S-E"]["status"] == "pending" and "where S" in st["S-E"]["why"]
    assert st["S-R"]["status"] == "pending"
    assert st["S-B1"]["status"] in S.FINAL and st["S-A"]["status"] in S.FINAL
    assert code == S.EXIT_PENDING


def test_server_sweep_waits_for_its_rerank_server_and_names_it(idx, tmp_path, monkeypatch):
    monkeypatch.setattr(SR, "TEST_SERVICES", {"status_fn": lambda profile: [], "judge_endpoints": None,
                                              "judge_transport": None})
    monkeypatch.setattr(SR.Services, "judge_urls", lambda self: [])
    code, out = SR.drive(idx, sweeps_file=_file(tmp_path, [SS]), where="S", judge="auto", check_preflight=False)
    st = S.load_state(idx)["sweeps"]["S-R"]
    assert st["status"] == "pending" and st["servers"] == ["rerank-qwen3-4b"]
    assert "local reranker qwen3-reranker-4b" in st["why"]
    assert code == S.EXIT_PENDING and out["next"] == "S-R: scripts/serve-model.sh rerank-qwen3-4b start"


def test_preflight_names_missing_references_and_needs_the_hosted_flag(idx, monkeypatch):
    from paperparse_ext.index.layout import repo_root
    cfg = S.load(repo_root() / S.DEFAULT_FILE)
    pf = SR.preflight(idx, cfg, where="S", only=["S-E", "S-R"])
    assert any("no reference vectors for qwen3-embedding-8b" in e for e in pf["errors"])
    assert any("bench/ladder.json" in e for e in pf["errors"])  # the ladder's first pass comes first
    assert pf["checks"]["hosted"]["total_usd"] > 0 and any("--allow-hosted" in w for w in pf["warnings"])
    pf = SR.preflight(idx, cfg, where="S", only=["S-E"], allow_hosted=True, max_usd=1e-9)
    assert any("hosted estimate" in e for e in pf["errors"])
    pf = SR.preflight(idx, cfg, where="L", only=["S-A"])
    assert pf["errors"] == [] and any("ladder" in w for w in pf["warnings"])
    code, out = SR.drive(idx, where="S", only=["S-E"])
    assert code == S.EXIT_USAGE and out["error"]["code"] == "preflight"
    code, out = SR.drive(idx, where="S", only=["S-E"], allow_hosted=True, max_usd=80)
    assert code == S.EXIT_USAGE and "56" in out["error"]["message"]


def test_index_cli_run_sweeps_bundle_and_plan(idx, tmp_path):
    from index_helpers import run

    from paperparse_ext.findbench import eval_cli
    rc, out, err = run("run", "sweeps", "--index", idx, "--where", "L", "--only", "S-A", "--judge", "off")
    assert rc == 0 and out["statuses"] == {"S-A": "default kept"}, (out, err[-1500:])
    man = json.loads((idx / "state" / "sweeps.json").read_text())
    assert man["status"] == "done" and man["gate"] == "pass"
    rc = eval_cli.main(["sweep", "bundle", "--index", str(idx), "--out", str(tmp_path / "b.tar.gz")])
    import tarfile
    names = tarfile.open(tmp_path / "b.tar.gz").getnames()
    assert rc == 0 and "bench/sweeps/state.json" in names and "reports/sweeps.md" in names
    assert not [n for n in names if n.startswith("vectors/") or (n.startswith("bench/sweeps/runs/")
                                                               and n.endswith(".jsonl"))]
    plan = SR.plan(idx, S.load(SR.Path(__file__).resolve().parents[1] / S.DEFAULT_FILE), where="L")
    rows = {r["id"]: r for r in plan["sweeps"]}
    assert rows["S-A"]["status"] == "default kept" and rows["S-E"]["est_gpu_hours"] == 2.0
    assert plan["est_gpu_hours_total"] > 30 and not rows["S-E"]["runs_here"]


def test_header_fail20_branch_is_evaluated_when_the_ndcg_branch_is_not_confirmed():
    """PKG-181 review nit carried here: ``gates.header`` tries the -20 % fail@20 branch also after a rejected
    nDCG gain."""
    qs = [q(i, "qs-q") for i in range(80)]
    split = {x["qid"]: ("tuning" if i % 2 == 0 else "held_out") for i, x in enumerate(qs)}
    sc = {"hdr": {}, "hdr_llm": {}}
    for i, x in enumerate(qs):
        t = split[x["qid"]] == "tuning"
        wob = 0.01 if (i // 2) % 2 else -0.01
        sc["hdr"][x["qid"]] = {G.NDCG: 0.4, "fail@20": 0.5}
        sc["hdr_llm"][x["qid"]] = {G.NDCG: 0.4 + (0.06 if t else -0.06) + wob, "fail@20": 0.2 + wob}
    ev = G.Evidence(scored=sc, qmap={x["qid"]: x for x in qs}, units={x["qid"]: x["qid"] for x in qs},
                    counts={"qs-q": True}, ops={})
    ev.split = split
    g = G.header(ev)
    assert g["verdict"] == "pass" and g["choice"] == "hdr_llm" and g["fail20_cut_qsq"] == pytest.approx(0.6, abs=0.01)



def test_disk_preflight_refuses_when_the_probe_reports_too_little(idx, monkeypatch):
    from paperparse_ext.index.layout import repo_root
    cfg = S.load(repo_root() / S.DEFAULT_FILE)
    monkeypatch.setattr(SR, "_disk_estimate", lambda root, scope: 5 << 30)
    monkeypatch.setattr(SR, "free_bytes", lambda root: 2 << 30)
    pf = SR.preflight(idx, cfg, where="L", only=["S-A"])
    assert any(e.startswith("free disk 2.1 GB < estimated 5.4 GB") for e in pf["errors"]), pf["errors"]
    code, out = SR.drive(idx, where="L", only=["S-A"])
    assert code == S.EXIT_USAGE and out["error"]["code"] == "preflight" and "free disk" in out["error"]["message"]
    monkeypatch.setattr(SR, "free_bytes", lambda root: (5 << 30) + (2 << 30))
    assert not [e for e in SR.preflight(idx, cfg, where="L", only=["S-A"])["errors"] if "free disk" in e]
