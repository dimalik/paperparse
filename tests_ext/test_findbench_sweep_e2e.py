"""PKG-20261127-186 delta review: an unforced end-to-end run on a synthetic known-item index (≥ 20 units, a real
gain, a rule-based judge at full coverage, four drives, a re-check), the judged re-check, judge errors, visit 2
without build-specific keys, the clamped IVF list count, the disk estimate and S-T's iteration."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from paperparse_ext.findbench import sweep as S
from paperparse_ext.findbench import sweep_report as R
from paperparse_ext.findbench import sweep_run as SR
from test_findbench_sweep import QS, SA, SW, _ev, _file, _table, idx  # noqa: F401
from test_findbench_sweep_state import SN, _dense_index, _match, force


@pytest.fixture(autouse=True)
def _plenty_of_disk(monkeypatch):
    """The disk preflight never reads the real filesystem in tests (its refusal path is tested explicitly)."""
    monkeypatch.setattr(SR, "free_bytes", lambda root: 1 << 50)


N = 80
FILL = " ".join(["widgets", "of", "the", "large", "scale", "study"])
JUDGE_URL = "http://127.0.0.1:9/v1"
_SYN: dict = {}


def _marker(i: int) -> str:
    return f"zq{i:03d}x"


def _synthetic_db(path: Path) -> None:
    """``N`` papers whose long title holds a unique marker, and ``N`` unlinked distractors repeating the marker
    in a short body: at title weight 2 the distractor ranks first, at 8 the paper does."""
    from paperparse_ext.corpus.db import open_db
    if path.exists():
        path.unlink()
    s = open_db(path)
    recs = []
    for i in range(N):
        m = _marker(i)
        recs.append((f"g{i:03d}", f"P{i:03d}", f"{m} {FILL}", "our study of method results data model analysis"))
        recs.append((f"d{i:03d}", f"D{i:03d}", "unrelated notes", f"{m} {m} {m}"))
    with s.conn:
        s.conn.executemany("INSERT INTO paper(paper_id, source_sha256, title) VALUES (?,?,?)",
                           [(r[1], "0" * 64, r[2]) for r in recs])
        s.conn.executemany("INSERT INTO chunk(chunk_id, paper_id, kind, ordinal, header, body, text_embed, "
                           "text_sha256, meta) VALUES (?,?,?,?,?,?,?,?,?)",
                           [(r[0], r[1], "passage", 0, r[2], r[3], r[3], hashlib.sha256(r[3].encode()).hexdigest(),
                             "{}") for r in recs])
        cols = ("chunk_id", "paper_id", "kind", *s.fts_columns)
        rows = [(r[0], r[1], "passage", *[{"title": r[2], "body": r[3]}.get(c, "") for c in s.fts_columns])
                for r in recs]
        s.conn.executemany(f"INSERT INTO chunk_fts({', '.join(cols)}) VALUES ({','.join('?' * len(cols))})", rows)
    s.close()


def known_item_index(tmp_path_factory, dst: Path) -> Path:
    """The stage fixture (its stages current) with a synthetic corpus and one known-item query per paper (each
    query its own unit: a 50 / 50 split gives about 40 / 40 units)."""
    from bench_helpers import bench_index, copy
    if "src" not in _SYN:
        src = copy(bench_index(tmp_path_factory), tmp_path_factory.mktemp("known-item") / "idx")
        _synthetic_db(src / "corpus.sqlite")
        sdir = src / "bench" / "sets"
        man = json.loads((sdir / "manifest.json").read_text())
        for name, e in man["sets"].items():
            e.update(n=0, counts=False)
            (sdir / f"{name}.jsonl").unlink(missing_ok=True)
        qs = [{"qid": f"qsg-{i:03d}", "set": "qs-g", "type": "T1", "target": "passage", "query": _marker(i),
               "origin": "llm", "status": "ok", "source": {"paper_ids": [f"P{i:03d}"]},
               "gold": {"chunk_ids": [f"g{i:03d}"], "paper_ids": [f"P{i:03d}"], "sections": []}} for i in range(N)]
        (sdir / "qs-g.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qs))
        man["sets"]["qs-g"].update(n=N, counts=True)
        man.setdefault("core", {})["buckets"] = {}
        (sdir / "manifest.json").write_text(json.dumps(man))
        for f in ("core.jsonl",):
            (src / "bench" / "gold" / f).unlink(missing_ok=True)
        (sdir / "split.json").unlink(missing_ok=True)
        _SYN["src"] = src
    return shutil.copytree(_SYN["src"], dst, symlinks=True)


def rule_judge(errors: bool = False):
    """Grade 2 when the record's header (the line after "Record …:") holds the request's marker, else 0."""
    def send(body):
        text = body["messages"][0]["content"]
        if text == "ping":
            return {"choices": [{"message": {"content": "{}"}}]}
        if errors:
            raise OSError("judge down")
        req = re.search(r"Request:\n(.*)\n", text).group(1).strip()
        header = text.split("section):\n", 1)[1].split("\n", 1)[0]
        g = 2 if req in header else 0
        return {"choices": [{"message": {"content": json.dumps({"grade": g})}}], "model": "rule-judge"}
    return send


@pytest.fixture
def ki(tmp_path_factory, tmp_path, monkeypatch):
    root = known_item_index(tmp_path_factory, tmp_path / "ki")
    monkeypatch.setattr(SR, "TEST_SERVICES", {"status_fn": lambda p: [], "judge_endpoints": [JUDGE_URL],
                                              "judge_transport": rule_judge()})
    return root


SB1 = {"id": "S-B1", "title": "title weight", "kind": "search", "params": {"bm25_weights.title": [2, 8]},
       "joint": False, "default": {"bm25_weights.title": 2}, "sets": {"primary": ["qs-g"], "must_not_lose": []},
       "primary_metric": "primary_ndcg@10", "secondary": [], "min_gain": 2, "tiebreak": [], "needs": "none",
       "where": "L", "depends_on": []}
SAR = dict(SA, sets={"primary": ["qs-g"], "must_not_lose": []}, primary_metric="primary_ndcg@10", recheck=True)


def _mt(root):
    return {p.name: p.stat().st_mtime_ns for p in (root / S.RUNS_DIR).glob("*.jsonl")}


# --- the unforced end-to-end run -----------------------------------------------------------------------

def test_unforced_end_to_end_four_drives_with_the_judge(ki, tmp_path):
    f = _file(tmp_path, [SB1, SAR])
    seen = []
    for i in range(4):
        code, out = SR.drive(ki, sweeps_file=f, where="S", check_preflight=False)
        st = S.load_state(ki)
        b1 = st["sweeps"]["S-B1"]
        assert code == S.EXIT_OK and out["statuses"] == {"S-B1": "adopted", "S-A": "default kept"}, (i, out, b1)
        seen.append(({k: v["key"] for k, v in st["sweeps"].items()}, st["recheck"], _mt(ki)))
    sel = b1["selection"]
    assert b1["adopted_values"] == {"bm25_weights.title": 8} and b1["judged"] and b1["judge_mode"] == "judged"
    assert sel["gain"] > 0.3 and sel["interval"][0] > 0 and sel["n_units"] >= 30
    assert b1["adoption"]["confirmation"] == "confirmed" and b1["adoption"]["held_out"]["n_units"] >= 30
    assert seen[0] == seen[1] == seen[2] == seen[3]  # stable: same keys, re-check, run files
    assert seen[0][1]["done"] and seen[0][1]["sweeps"]["S-A"]["interaction"] in ("same winner",)
    from paperparse_ext.findbench.judge import load_judgments
    j = load_judgments(ki / "bench" / "judgments.jsonl")
    assert sum(len(v) for v in j.values()) >= N  # every pooled pair graded (full coverage)
    md = (ki / "reports" / "sweeps.md").read_text()
    assert "adopted 1 (confirmed 1)" in md


def test_judged_recheck_flip_survives_the_second_walk(ki, tmp_path, monkeypatch):
    real_sel, real_conf = S.select, S.confirm

    def select(sweep, ev, arms):
        if sweep["id"] != "S-A":
            return real_sel(sweep, ev, arms)
        d = next(a for a in arms if a.get("default"))
        title = ((d["variant"].get("params") or {}).get("bm25_weights") or {}).get("title")
        want = {"agg": "mean3"} if title == 8 else {"agg": "sum3"}
        w = next(a for a in arms if _match(a, want) and not a.get("default")) if not _match(d, want) else None
        base = {"default": d["name"], "metric": sweep["primary_metric"], "table": [], "skipped": [], "branch": "gain"}
        return ({**base, "status": "selected", "winner": w["name"], "gain": 0.1, "interval": [0.05, 0.15],
                 "why": "forced"} if w else {**base, "status": "default", "winner": d["name"], "why": "forced"})

    def confirm(sweep, sel, ev):
        if sweep["id"] != "S-A":
            return real_conf(sweep, sel, ev)
        return {"status": "adopted" if sel["status"] == "selected" else "default kept", "confirmation": "confirmed",
                "held_out": None, "why": sel["why"]}
    monkeypatch.setattr(S, "select", select)
    monkeypatch.setattr(S, "confirm", confirm)
    sa3 = dict(SAR, params={"agg": ["max", "sum3", "mean3"]})
    f = _file(tmp_path, [sa3, SB1])
    SR.drive(ki, sweeps_file=f, where="S", check_preflight=False)
    st = S.load_state(ki)
    assert st["sweeps"]["S-B1"]["adopted_values"] == {"bm25_weights.title": 8}  # adopted by the real rule
    assert st["sweeps"]["S-A"]["adopted_values"] == {"agg": "mean3"}  # flipped by the re-check, judge on
    assert st["recheck"]["done"] and st["recheck"]["sweeps"]["S-A"]["interaction"] == "winner changed"
    log = (ki / "logs" / "sweeps.log").read_text()
    assert "S-A: adopted (current; not re-run)" in log  # the second walk accepted the flipped record's key
    keys = {k: v["key"] for k, v in st["sweeps"].items()}
    for _ in range(2):
        SR.drive(ki, sweeps_file=f, where="S", check_preflight=False)
        st = S.load_state(ki)
        assert st["sweeps"]["S-A"]["adopted_values"] == {"agg": "mean3"}
        assert {k: v["key"] for k, v in st["sweeps"].items()} == keys


# --- judge errors ---------------------------------------------------------------------------------------

def test_judge_errors_and_a_down_judge_leave_the_sweep_pending(ki, tmp_path, monkeypatch):
    monkeypatch.setattr(SR, "TEST_SERVICES", {"status_fn": lambda p: [], "judge_endpoints": [JUDGE_URL],
                                              "judge_transport": rule_judge(errors=True)})
    code, out = SR.drive(ki, sweeps_file=_file(tmp_path, [SB1]), where="S", check_preflight=False)
    st = S.load_state(ki)["sweeps"]["S-B1"]
    assert code == S.EXIT_PENDING and st["status"] == "pending" and "judge error" in st["why"]
    assert SR._not_final_judge({"status": "adopted"}, {"status": "selected"}, "judged", {"errors": 1})["status"] == \
        "pending"
    rec = {"status": "adopted", "adoption": {"confirmation": "not confirmed (held-out pools not fully judged)"}}
    assert SR._not_final_judge(rec, {"status": "selected"}, "judged", None, required=True)["status"] == "pending"
    assert SR._not_final_judge(rec, {"status": "selected"}, "gold", None, required=False)["status"] == "adopted"


def test_must_not_lose_and_human_sign_need_full_coverage():
    ev = _ev(_table({"D": 0.0, "A": 0.10, "B": 0.0}, noise={"A": 0.01}))
    ev.coverage = {v: {x["qid"]: not x["qid"].startswith("qs-c") for x in QS} for v in ("D", "A", "B")}
    arms = [{"name": "D", "values": {"x": "d"}, "changed": [], "default": True, "selectable": True},
            {"name": "A", "values": {"x": "a"}, "changed": ["x"], "default": False, "selectable": True}]
    sw = dict(SW, sets={"primary": ["qs-g"], "must_not_lose": [{"sets": ["qs-c"], "metric": "paper_recall@20"}]})
    t = S.test_candidate(sw, ev, arms[1], arms[0])
    assert not t["ok"] and "pools not fully judged" in t["why"]
    sw2 = dict(SW, human_sign=True, sets={"primary": ["qs-g"], "must_not_lose": []})
    t = S.test_candidate(sw2, ev, arms[1], arms[0])
    assert not t["ok"] and "human-origin pools not fully judged" in t["why"]


# --- visit 2 without build-specific keys; the clamped nlist ---------------------------------------------

def test_visit_two_carries_the_first_stage_type_only():
    cfg = {"sha256": "x", "sweeps": [dict(SN, id="S-N")]}
    state = {"sweeps": {"S-N": {"status": "adopted"}},
             "adopted": {"values": {"ann.type": "hnsw", "ann.hnsw.M": 32, "ann.hnsw.efConstruction": 200,
                                    "ann.hnsw.efSearch": 64, "first_stage": "hnsw"},
                         "params": {"ann_key": "M32-efc200", "ef_search": 64, "nprobe": 8, "rescore": 500,
                                    "first_stage": "hnsw", "agg": "sum3"}}}
    out = R.emit_config(cfg, state, {"schema": "x"})
    assert out["sweeps_adopted"]["params"] == {"rescore": 500, "first_stage": "hnsw", "agg": "sum3"}
    assert out["sweeps_adopted"]["values"]["first_stage"] == "hnsw"
    from paperparse_ext.findbench import ladder
    inv = {"sweeps": {"adopted": {"params": state["adopted"]["params"]}}}
    b = ladder._base({"chosen": {"arm": "qwen3-embedding-0.6b"}}, inv)
    assert b["params"] == {"rescore": 500, "first_stage": "hnsw", "agg": "sum3"}


def test_a_clamped_nlist_is_never_emitted_and_the_full_build_resweeps_around_the_design_default(
        idx, tmp_path, monkeypatch):
    _dense_index(idx, monkeypatch)
    sn = dict(SN, params={"ann.type": ["ivfpq"], "ann.ivfpq.nlist": [4096, 16384, 65536], "ann.ivfpq.m": [64],
                          "ann.ivfpq.nprobe": [16]},
              default={"ann.type": "ivfpq", "ann.ivfpq.nlist": 16384, "ann.ivfpq.m": 64, "ann.ivfpq.nprobe": 16})
    nl = SR._clamp_nlist(4096, 300)
    d = idx / "ann" / "qwen3-embedding-0.6b"
    d.mkdir(parents=True)
    (d / "recall.sn.json").write_text(json.dumps({"rows": [
        {"type": "ivfpq", "key": f"nlist{nl}-m64", "ef_search": None, "nprobe": 16, "rescore": None,
         "recall_at_10": 0.99, "recall_at_100": 0.99, "p95_ms": 1.0, "rank_ms": 1.0}]}))
    f = _file(tmp_path, [sn])
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False, rounds=1)
    st = S.load_state(idx)
    rec = st["sweeps"]["S-N"]
    assert rec["status"] == "adopted" and rec["adopted_params"]["ann_key"] == f"nlist{nl}-m64"
    assert rec["adopted_values"]["ann.ivfpq.nlist"] == 16384 and rec["clamped"]["adopted_nlist"]["used_here"] == nl
    for s_ in st["sweeps"].values():
        s_["status"] = s_.get("status") if s_.get("status") in S.FINAL else "default kept"
    out = R.emit_config(S.load(f), st, {"schema": "x"}, allow_incomplete=True)
    assert out["resweep"]["S-N"]["ann.ivfpq.nlist"] == [4096, 16384, 65536]
    assert out["sweeps_adopted"]["values"]["ann.ivfpq.nlist"] == 16384 and "ann_key" not in out["sweeps_adopted"][
        "params"]


# --- disk estimate ---------------------------------------------------------------------------------------

def test_disk_estimate_dedupes_and_uses_the_arms_own_width(tmp_path):
    from ann_helpers import clustered, records, write_vectors
    m4 = "qwen3-embedding-4b"
    write_vectors(tmp_path / "vectors" / m4, records(500), clustered(500, 2560, seed=1, clusters=4), model_id=m4)
    (tmp_path / "bench" / "sweeps").mkdir(parents=True)
    (tmp_path / "bench" / "sweeps" / "state.json").write_text(json.dumps({"adopted": {"values": {"embedder": m4}}}))
    se = {"id": "S-E", "params": {"embedder": [m4], "dims": [1024]}, "default": {"embedder": m4, "dims": 1024}}
    one = SR._disk_estimate(tmp_path, [se])
    assert one == 500 * 1024 * 2 and SR._disk_estimate(tmp_path, [se, dict(se, id="S-E2")]) == one  # one directory
    sc = {"id": "S-C", "params": {"chunk.max_tokens": [200]}, "default": {"chunk.max_tokens": 200}}
    est = SR._disk_estimate(tmp_path, [sc])
    assert est >= 500 * 2 * 2560 * 2  # 400 / 200 = twice the rows, at the 4B arm's own width
    sn = {"id": "S-N", "rule": "first_stage", "params": {"ann.type": ["binary"]}, "default": {"ann.type": "binary"}}
    assert SR._disk_estimate(tmp_path, [sn]) == 500 * 2560 // 8


# --- S-T iterates until no switch passes ---------------------------------------------------------------

def test_record_type_sweep_removes_two_failing_lists_in_one_run(idx, tmp_path, monkeypatch):
    cfg = json.loads((idx / "index.json").read_text())
    cfg["sweeps_adopted"] = {"values": {"lists.row-bm25": True, "lists.cited-bm25": True}, "params": {}}
    (idx / "index.json").write_text(json.dumps(cfg))
    force(monkeypatch, lambda sweep, arms: next((a for a in arms if not a.get("default") and a["changed"] and all(
        a["values"][p] is False for p in a["changed"])), None))
    stt = dict(SA, id="S-T", iterate=True, params={"lists.row-bm25": [True, False], "lists.cited-bm25": [True, False]},
               default={"lists.row-bm25": "@base", "lists.cited-bm25": "@base"}, tiebreak=[{"changed_to": False}])
    SR.drive(idx, sweeps_file=_file(tmp_path, [stt]), where="L", judge="off", check_preflight=False)
    rec = S.load_state(idx)["sweeps"]["S-T"]
    assert rec["status"] == "adopted" and rec["adopted_values"] == {"lists.row-bm25": False, "lists.cited-bm25": False}
    assert len(rec["steps"]) == 2


def test_iterate_key_covers_every_step(idx, tmp_path, monkeypatch):
    """A change seen only by a later step's arms re-runs the sweep (the record's key hashes every step's key)."""
    cfg = json.loads((idx / "index.json").read_text())
    cfg["sweeps_adopted"] = {"values": {"lists.row-bm25": True, "lists.cited-bm25": True}, "params": {}}
    (idx / "index.json").write_text(json.dumps(cfg))
    force(monkeypatch, lambda sweep, arms: next((a for a in arms if not a.get("default") and a["changed"] and all(
        a["values"][p] is False for p in a["changed"])), None))
    stt = dict(SA, id="S-T", iterate=True, params={"lists.row-bm25": [True, False], "lists.cited-bm25": [True, False]},
               default={"lists.row-bm25": "@base", "lists.cited-bm25": "@base"}, tiebreak=[{"changed_to": False}])
    f = _file(tmp_path, [stt])
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    rec = S.load_state(idx)["sweeps"]["S-T"]
    keys = [r["key"] for r in rec["step_records"]]
    assert len(keys) == 2 and rec["key"] == SR._key(kind="iterate", steps=keys)  # both switches: 2 steps
    SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
    assert "S-T: adopted (current; not re-run)" in (idx / "logs" / "sweeps.log").read_text()
    for i in (1, 0):  # as if only that step's inputs had changed (1: the later step only)
        st = S.load_state(idx)
        st["sweeps"]["S-T"]["step_records"][i]["key"] = "changed"
        S.save_state(idx, st)
        n0 = (idx / "logs" / "sweeps.log").read_text().count("S-T: adopted —")
        SR.drive(idx, sweeps_file=f, where="L", judge="off", check_preflight=False)
        rec = S.load_state(idx)["sweeps"]["S-T"]
        assert (idx / "logs" / "sweeps.log").read_text().count("S-T: adopted —") == n0 + 1  # re-evaluated
        assert [r["key"] for r in rec["step_records"]] == keys and rec["adopted_values"] == {
            "lists.row-bm25": False, "lists.cited-bm25": False}
