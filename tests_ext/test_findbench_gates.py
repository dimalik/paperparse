"""PKG-20261127-181: every gate on constructed score tables (pass, fail, interval includes 0, a set with
``counts: false`` ignored, ``reviewed: false`` by default)."""

from __future__ import annotations

import pytest

from paperparse_ext.findbench import gates as G
from paperparse_ext.findbench.report import gate_flips


def q(i, set_="qs-g", type_="T2", target="passage", origin="llm", paper=None):
    return {"qid": f"{set_}-{i}", "set": set_, "_sets": [set_], "type": type_, "target": target, "origin": origin,
            "source": {"paper_ids": [paper or f"P{set_}{i}"]}, "gold": {"paper_ids": []}}


def ev_of(queries, scores: dict, counts=None, ops=None, reviewed=False):
    """``scores``: ``{variant: {qid: {metric: value}}}``; every query its own unit."""
    qmap = {x["qid"]: x for x in queries}
    sets = {s for x in queries for s in x["_sets"]}
    return G.Evidence(scored=scores, qmap=qmap, units={k: k for k in qmap},
                      counts=counts or {s: True for s in sets}, ops=ops or {}, reviewed=reviewed)


def table(qs, base: dict, gain: dict | float, metric=G.NDCG):
    """Two variants: ``base`` value per query and ``base + gain``."""
    a, b = {}, {}
    for x in qs:
        g = gain[x["qid"]] if isinstance(gain, dict) else gain
        b[x["qid"]] = {metric: base}
        a[x["qid"]] = {metric: base + g}
    return a, b


REC = [q(i) for i in range(40)]
HUM = [q(i, "qs-q", origin="human") for i in range(20)]


def test_g2_pass_fail_interval_and_counts_false():
    qs = REC + HUM
    a, b = table(qs, 0.4, 0.05)
    ev = ev_of(qs, {"hybrid": a, "bm25": b})
    g = G.g2(ev)
    assert g["verdict"] == "pass" and g["value"] == pytest.approx(0.05) and g["reviewed"] is False
    assert g["interval"][0] > 0 and g["evidence_variants"] == ["hybrid", "bm25"] and g["n"] == 60
    assert set(g) >= {"gate", "verdict", "value", "threshold", "interval", "evidence_variants", "reviewed"}
    # below the minimum gain
    a, b = table(qs, 0.4, 0.01)
    assert G.g2(ev_of(qs, {"hybrid": a, "bm25": b}))["verdict"] == "fail"
    # a large mean gain whose interval includes 0 (one query carries it)
    gains = {x["qid"]: (-0.02 if i else 3.0) for i, x in enumerate(qs)}
    a, b = table(qs, 0.4, gains)
    g = G.g2(ev_of(qs, {"hybrid": a, "bm25": b}))
    assert g["verdict"] == "fail" and g["interval"][0] < 0 < g["interval"][1] and "interval includes 0" in g["why"]
    # the human-origin set disagrees in sign: not adopted (C-rules PKG-180)
    gains = {x["qid"]: (0.08 if x["origin"] == "llm" else -0.02) for x in qs}
    a, b = table(qs, 0.4, gains)
    g = G.g2(ev_of(qs, {"hybrid": a, "bm25": b}))
    assert g["verdict"] == "fail" and "disagree" in g["why"]
    # no human-origin query counts: the sign cannot be confirmed
    a, b = table(qs, 0.4, 0.05)
    g = G.g2(ev_of(qs, {"hybrid": a, "bm25": b}, counts={"qs-g": True, "qs-q": False}))
    assert g["verdict"] == "not decided" and g["n"] == 40  # qs-q shown, not in the gate
    # nothing counts: not decided
    g = G.g2(ev_of(qs, {"hybrid": a, "bm25": b}, counts={"qs-g": False, "qs-q": False}))
    assert g["verdict"] == "not decided" and "no counting" in g["why"]


def test_g0_g1_on_recall():
    qs = [q(i) for i in range(20)] + [q(i, type_="T3", target="result") for i in range(20, 40)]
    good = {x["qid"]: {"recall_deep": 1.0} for x in qs}
    bad = {x["qid"]: {"recall_deep": 0.0 if i % 2 else 1.0} for i, x in enumerate(qs)}
    assert G.g0(ev_of(qs, {"bm25": good}))["verdict"] == "pass"
    assert G.g0(ev_of(qs, {"bm25": bad}))["verdict"] == "fail"
    assert G.g1(ev_of(qs, {"hybrid": good}))["verdict"] == "pass"
    assert G.g1(ev_of(qs, {}))["verdict"] == "not decided"


def test_keep_rules_and_slices():
    qs = REC + [q(i, "qs-r", "T3", "result") for i in range(20)]
    a, b = table(qs, 0.3, 0.06, metric=G.HIT5)
    ops = {"+row-bm25": {"status": "ok", "baseline": "base@6"}, "base@6": {"status": "ok"}}
    assert G.keep_row_bm25(ev_of(qs, {"+row-bm25": a, "base@6": b}, ops=ops))["verdict"] == "pass"
    assert G.keep_row_bm25(ev_of(qs, {"+row-bm25": a, "base@6": b}, ops=ops, counts={"qs-g": True, "qs-r": False})
                           )["verdict"] == "not decided"
    # +context: gains on figures but one slice loses more than 1 point
    figs = [q(i, "qs-s", "T4", "figure") for i in range(20)] + [q(i, "qs-s", "T3", "table") for i in range(20, 30)]
    gains = {x["qid"]: (0.2 if x["type"] == "T4" else -0.05) for x in figs}
    a, b = table(figs, 0.3, gains, metric=G.HIT5)
    g = G.keep_context(ev_of(figs, {"+context": a, "base@6": b},
                                ops={"+context": {"baseline": "base@6"}, "base@6": {}}))
    assert g["verdict"] == "fail" and "qs-s/T3" in g["slice_losses"]


def test_paper_gates_on_human_origin_sets():
    qs = [q(i, "qs-c", "T6", "paper", "citation") for i in range(30)] + [q(i, "G-a", "T6", "paper", "citation")
                                                                           for i in range(30, 40)]
    a, b = table(qs, 0.5, 0.04, metric=G.R20)
    ops = {"+cited": {"baseline": "base@7"}, "base@7": {}}
    assert G.g_cc(ev_of(qs, {"+cited": a, "base@7": b}, ops=ops))["verdict"] == "pass"
    llm = [dict(x, origin="llm") for x in qs]
    assert G.g_cc(ev_of(llm, {"+cited": a, "base@7": b}, ops=ops))["verdict"] == "not decided"
    a, b = table(qs, 0.5, 0.025, metric=G.R20)
    ops = {"+card1": {"baseline": "base@8"}, "base@8": {}}
    assert G.g_kw2(ev_of(qs, {"+card1": a, "base@8": b}, ops=ops), "+card1")["verdict"] == "fail"


def test_g_ann2_choice_and_g_rr_cheapest():
    qs = REC
    exact = {x["qid"]: {G.NDCG: 0.5} for x in qs}
    near = {x["qid"]: {G.NDCG: 0.495} for x in qs}
    far = {x["qid"]: {G.NDCG: 0.45} for x in qs}
    ops = {"dense-ann-hnsw": {"latency": {"total": {"p95": 3.0}}}, "dense-ann-binary": {"latency": {"total": {"p95": 9.0}}},
           "dense-ann-ivfpq": {"latency": {"total": {"p95": 1.0}}}}
    g = G.g_ann2(ev_of(qs, {"dense-exact": exact, "dense-ann-hnsw": near, "dense-ann-binary": near,
                            "dense-ann-ivfpq": far}, ops=ops), ["hnsw", "binary", "ivfpq"])
    assert g["verdict"] == "pass" and g["choice"] == "hnsw"  # ivfpq is fastest but loses 5 points
    r0 = {x["qid"]: {G.NDCG: 0.5} for x in qs}
    up = {x["qid"]: {G.NDCG: 0.56} for x in qs}
    flat = {x["qid"]: {G.NDCG: 0.51} for x in qs}
    arms = ["rerank-qwen3-reranker-8b@50", "rerank-qwen3-reranker-4b@200", "rerank-qwen3-reranker-4b@100",
            "rerank-qwen3-reranker-4b@50"]
    g = G.g_rr(ev_of(qs, {"R-0": r0, arms[0]: up, arms[1]: up, arms[2]: up, arms[3]: flat}), arms)
    assert g["verdict"] == "pass" and g["choice"] == "rerank-qwen3-reranker-4b@100"
    g = G.g_rr(ev_of(qs, {"R-0": r0, arms[3]: flat}), arms[3:])
    assert g["verdict"] == "fail" and g["choice"] is None


def test_storage_form_and_header():
    qs = REC
    full = {x["qid"]: {G.NDCG: 0.50} for x in qs}
    i8 = {x["qid"]: {G.NDCG: 0.495} for x in qs}
    cut = {x["qid"]: {G.NDCG: 0.47} for x in qs}
    g = G.storage_form(ev_of(qs, {"d": full, "d@int8": i8, "d@1024": cut}), "d", ["d@1024", "d@int8"])
    assert g["choice"] == "d@int8"  # @1024 is smaller here but loses 3 points
    hq = [q(i, "qs-q", origin="human") for i in range(60)]
    hdr = {x["qid"]: {G.NDCG: 0.5, "fail@20": 1.0 if i < 30 else 0.0} for i, x in enumerate(hq)}
    llm = {x["qid"]: {G.NDCG: 0.5, "fail@20": 1.0 if i < 15 else 0.0} for i, x in enumerate(hq)}
    g = G.header(ev_of(hq, {"hdr": hdr, "hdr_llm": llm}))
    assert g["verdict"] == "pass" and g["choice"] == "hdr_llm" and g["fail20_cut_qsq"] == pytest.approx(0.5)
    assert g["fail20"]["interval"][1] < 0  # paired over split units, interval excluding 0
    # the reviewer's probe: 2 → 1 failures out of 20 is a 50 % cut whose interval includes 0 → hdr stays
    hq = [q(i, "qs-q", origin="human") for i in range(20)]
    hdr = {x["qid"]: {G.NDCG: 0.5, "fail@20": 1.0 if i < 2 else 0.0} for i, x in enumerate(hq)}
    llm = {x["qid"]: {G.NDCG: 0.5, "fail@20": 1.0 if i < 1 else 0.0} for i, x in enumerate(hq)}
    g = G.header(ev_of(hq, {"hdr": hdr, "hdr_llm": llm}))
    assert g["verdict"] == "fail" and g["choice"] == "hdr"
    g = G.header(ev_of(hq, {"hdr": hdr, "hdr_llm": hdr}))
    assert g["verdict"] == "fail" and g["choice"] == "hdr"


def test_reviewed_flag_and_flips():
    a, b = table(REC + HUM, 0.4, 0.05)
    g = G.g2(ev_of(REC + HUM, {"hybrid": a, "bm25": b}, reviewed=True))
    assert g["reviewed"] is True
    before = [{"gate": "G2", "verdict": "pass"}, {"gate": "aggregation", "verdict": "fail", "choice": "max"}]
    after = [{"gate": "G2", "verdict": "pass"}, {"gate": "aggregation", "verdict": "pass", "choice": "sum3"}]
    assert gate_flips(before, after) == ["aggregation: fail / max → pass / sum3"]


# --- audit-apply ----------------------------------------------------------------------------------

def _audit_index(root):
    """24 citation queries (qs-c, counting, 24 split units) whose gold paper only ``+card0`` finds; ``base@7``
    finds paper A, which the judge graded 0 and the human grades 2. Every pool is judged."""
    import json as _j
    sdir = root / "bench" / "sets"
    sdir.mkdir(parents=True)
    qs = [{"qid": f"c{i}", "set": "qs-c", "type": "T6", "target": "paper", "origin": "citation", "query": f"query {i}",
           "gold": {"paper_ids": [f"G{i}"], "chunk_ids": [], "sections": []},
           "source": {"paper_ids": [f"S{i}"]}, "exclude": {"paper_ids": [], "citing_paper_ids": []}} for i in range(24)]
    (sdir / "qs-c.jsonl").write_text("".join(_j.dumps(x) + "\n" for x in qs))
    (sdir / "manifest.json").write_text(_j.dumps({"sets": {"qs-c": {"n": 24, "counts": True, "minimum": 1}}}))
    runs = root / "bench" / "runs"
    runs.mkdir(parents=True)

    def line(v, qid, papers):
        return {"qid": qid, "variant": v, "mode": "bm25", "latency_ms": 1.0, "target": "paper",
                "hits": [{"rank": r, "chunk_id": f"{p}-c", "paper_id": p, "section_id": None} for r, p in
                         enumerate(papers, 1)], "pool": papers, "gold_units": [f"G{qid[1:]}"]}
    (runs / "base@7.jsonl").write_text("".join(_j.dumps(line("base@7", q["qid"], [f"A{q['qid'][1:]}", "X"])) + "\n"
                                               for q in qs))
    (runs / "+card0.jsonl").write_text("".join(_j.dumps(line("+card0", q["qid"], [f"G{q['qid'][1:]}", "X"])) + "\n"
                                               for q in qs))
    (runs / "run-meta.json").write_text(_j.dumps({"variants": {"base@7": {"status": "ok", "step": 7},
                                                               "+card0": {"status": "ok", "step": 7,
                                                                          "baseline": "base@7"}}}))
    (root / "bench" / "ladder.json").write_text(_j.dumps({"chosen": {}, "steps": {"7": {"variants": [
        {"name": "base@7"}, {"name": "+card0", "baseline": "base@7"}]}}}))
    xg = (0, 0, 1, 1, 2, 2) + (0,) * 18
    (root / "bench" / "judgments.jsonl").write_text("".join(
        _j.dumps({"qid": q["qid"], "chunk_id": f"A{q['qid'][1:]}-c", "grade": 0}) + "\n" for q in qs)
        + "".join(_j.dumps({"qid": q["qid"], "chunk_id": f"G{q['qid'][1:]}-c", "grade": 2}) + "\n" for q in qs)
        + "".join(_j.dumps({"qid": q["qid"], "chunk_id": "X-c", "grade": g}) + "\n" for q, g in zip(qs, xg)))
    return qs


def _sheet(path, rows):
    from paperparse_ext.findbench.report import AUDIT_COLUMNS
    path.write_text("\t".join(AUDIT_COLUMNS) + "\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows))


def test_audit_apply_kappa_reviewed_and_flipped_choice(tmp_path):
    from paperparse_ext.findbench.report import audit_apply
    from paperparse_ext.findbench.sets_common import query_sha256
    qs = _audit_index(tmp_path)
    sha = {q["qid"]: query_sha256(q) for q in qs}
    ev0 = G.Evidence.load(tmp_path)
    assert G.keep_card0(ev0)["verdict"] == "pass" and G.keep_card0(ev0)["reviewed"] is False
    # agreement: human vs judge on X-c (judge 0,0,1,1,2,2): human 0,1,1,1,2,2 -> binary 0,1,1,1,1,1 vs 0,0,1,1,1,1
    # po = 5/6, pa = 5/6, pb = 4/6, pe = 5/6*4/6 + 1/6*2/6 = 22/36, kappa = (30/36 - 22/36) / (14/36) = 8/14
    agree = [(q["qid"], sha[q["qid"]], "X-c", q["query"], "t", h) for q, h in zip(qs, (0, 1, 1, 1, 2, 2))]
    pools = [(q["qid"], sha[q["qid"]], f"A{q['qid'][1:]}-c", q["query"], "t", 2) for q in qs]
    _sheet(tmp_path / "agreement.tsv", agree)
    _sheet(tmp_path / "pools.tsv", pools)
    rep = audit_apply(tmp_path, tmp_path / "pools.tsv", tmp_path / "agreement.tsv")
    assert rep["kappa"] == pytest.approx(8 / 14) and rep["n"] == 6 and rep["reviewed"] is False
    assert any(x.startswith("keep-card0: pass → fail") for x in rep["flipped"])
    assert rep["deciding_pairs"]  # kappa < 0.6: the pairs that decide a gate are listed
    # a sheet in full agreement: reviewed, and the reports say so
    agree = [(q["qid"], sha[q["qid"]], "X-c", q["query"], "t", g) for q, g in zip(qs, (0, 0, 1, 1, 2, 2))]
    _sheet(tmp_path / "agreement.tsv", agree)
    rep = audit_apply(tmp_path, tmp_path / "pools.tsv", tmp_path / "agreement.tsv")
    assert rep["kappa"] == pytest.approx(1.0) and rep["reviewed"] is True and "deciding_pairs" not in rep
    ev1 = G.Evidence.load(tmp_path)
    g = G.keep_card0(ev1)
    assert g["reviewed"] is True and g["verdict"] == "fail"  # the human grades are laid over the judge's
    # a row whose query changed since the sheet was written is stale and not applied
    stale = [(qs[0]["qid"], "0" * 64, "A0-c", "old", "t", 0)]
    _sheet(tmp_path / "pools.tsv", stale)
    rep = audit_apply(tmp_path, tmp_path / "pools.tsv", tmp_path / "agreement.tsv")
    assert rep["stale"] == ["pools line 2: c0"]


# --- decision validity (C-rules PKG-181) ----------------------------------------------------------

def _paper_q(n, units):
    """``n`` paper-level human queries spread over ``units`` source papers."""
    return [dict(q(i, "qs-l", "T6", "paper", "human"), source={"paper_ids": [f"P{i % units}"]}) for i in range(n)]


@pytest.mark.parametrize("units, verdict", [(1, "not decided"), (2, "not decided"), (24, "pass")])
def test_unit_minimum_one_two_and_many_units(units, verdict):
    from paperparse_ext.findbench.metrics import unit_components
    qs = _paper_q(48, units)
    a, b = table(qs, 0.2, 0.05, metric=G.R20)
    ev = ev_of(qs, {"+card0": a, "base@7": b}, ops={"+card0": {"baseline": "base@7"}})
    ev.units = unit_components(qs)
    g = G.keep_card0(ev)
    assert g["verdict"] == verdict and g["n_units"] == units and g["n"] == 48
    assert g["largest_share"] == pytest.approx(1 / units if units < 48 else 1 / 48, rel=0.2)
    if units == 1:
        c = ev.cmp("+card0", "base@7", G.R20, ev.qids(G.PAPER_SETS))
        assert c["lo"] == c["hi"] and c["excludes_zero"] is False  # one unit: never excludes 0
    if units < 20:
        assert f"only {units} split unit" in g["why"]


def test_reviewer_probe_one_query_carries_a_one_unit_gain():
    qs = [dict(q(i, "qs-l", "T6", "paper", "human"), source={"paper_ids": ["P"]}) for i in range(30)]
    a = {x["qid"]: {G.R20: 0.2 + (1.0 if i == 0 else 0.0)} for i, x in enumerate(qs)}
    b = {x["qid"]: {G.R20: 0.2} for x in qs}
    ev = ev_of(qs, {"+card0": a, "hybrid": b})
    ev.units = {x["qid"]: "c:P" for x in qs}
    assert G.keep_card0(ev)["verdict"] == "not decided"
    ev.units = {x["qid"]: x["qid"] for x in qs}  # 30 units: the single jump has an interval including 0
    assert G.keep_card0(ev)["verdict"] == "fail"


def test_g150_and_held_out_only_sets_never_select():
    core = [dict(q(i, "qs-c", "T6", "paper", "citation"), _sets=["qs-c", "core", "G-a"]) for i in range(30)]
    user = [q(i, "qs-u", "T6", "paper", "human") for i in range(30)]
    qs = core + user
    a, b = table(qs, 0.3, 0.1, metric=G.R20)
    ev = ev_of(qs, {"+cited": a, "base@7": b}, counts={"qs-c": True, "G-a": True, "qs-u": True},
               ops={"+cited": {"baseline": "base@7"}})
    g = G.g_cc(ev)
    assert g["verdict"] == "not decided" and "no counting query" in g["why"]
    # the held-out-only flag of an added set is honoured
    added = [q(i, "late", "T6", "paper", "human") for i in range(30)]
    a, b = table(added, 0.3, 0.1, metric=G.R20)
    ev = ev_of(added, {"+cited": a, "base@7": b}, ops={"+cited": {"baseline": "base@7"}})
    ev.held_only = {"late"}
    assert G.g_cc(ev)["verdict"] == "not decided"


def test_split_selects_on_tuning_and_confirms_on_held_out():
    qs = [q(i, "qs-c", "T6", "paper", "citation") for i in range(80)]
    split = {x["qid"]: ("tuning" if i < 40 else "held_out") for i, x in enumerate(qs)}
    good = {x["qid"]: (0.1 if split[x["qid"]] == "tuning" else 0.06) for x in qs}
    a, b = table(qs, 0.3, good, metric=G.R20)
    ev = ev_of(qs, {"+cited": a, "base@7": b}, ops={"+cited": {"baseline": "base@7"}})
    ev.split = split
    g = G.g_cc(ev)
    assert g["verdict"] == "pass" and g["n"] == 40 and g["confirmation"] == "confirmed"
    weak = {x["qid"]: (0.1 if split[x["qid"]] == "tuning" else 0.02) for x in qs}  # < half the tuning gain
    a, b = table(qs, 0.3, weak, metric=G.R20)
    ev.scored = {"+cited": a, "base@7": b}
    g = G.g_cc(ev)
    assert g["verdict"] == "not confirmed" and g["confirmation"] == "rejected"
    # too few held-out units: the tuning choice stands, labelled
    few = {x["qid"]: ("tuning" if i < 40 else ("held_out" if i < 45 else "excluded")) for i, x in enumerate(qs)}
    ev.split = few
    g = G.g_cc(ev)
    assert g["verdict"] == "pass" and g["confirmation"] == "not confirmed (too few held-out units)"
    # unjudged held-out pools: also unconfirmed, never rejected
    ev.split = split
    ev.coverage = {v: {x["qid"]: split[x["qid"]] == "tuning" for x in qs} for v in ("+cited", "base@7")}
    g = G.g_cc(ev)
    assert g["verdict"] == "pass" and g["confirmation"] == "not confirmed (held-out pools not fully judged)"


def test_g2_confirms_on_the_metric_that_won():
    qs = [q(i) for i in range(80)] + [q(i, "qs-q", origin="human") for i in range(80)]
    split = {x["qid"]: ("tuning" if i % 2 == 0 else "held_out") for i, x in enumerate(qs)}
    # nDCG flat, Recall@25 +0.1 everywhere: G2 wins on recall and is confirmed on recall
    a = {x["qid"]: {G.NDCG: 0.4, "recall_deep": 0.6} for x in qs}
    b = {x["qid"]: {G.NDCG: 0.4, "recall_deep": 0.5} for x in qs}
    for x in qs:
        if x["origin"] == "human":
            a[x["qid"]][G.NDCG] = 0.41  # the human-origin sign agrees
    ev = ev_of(qs, {"hybrid": a, "bm25": b})
    ev.split = split
    g = G.g2(ev)
    assert g["verdict"] == "pass" and g["held_out"]["metric"] == "recall_deep" and g["confirmation"] == "confirmed"


def test_tolerance_choices_get_an_advisory_held_out_check():
    qs = [q(i) for i in range(80)]
    split = {x["qid"]: ("tuning" if i % 2 == 0 else "held_out") for i, x in enumerate(qs)}
    full = {x["qid"]: {G.NDCG: 0.50} for x in qs}
    i8 = {x["qid"]: {G.NDCG: 0.495 if split[x["qid"]] == "tuning" else 0.45} for x in qs}
    ev = ev_of(qs, {"d": full, "d@int8": i8})
    ev.split = split
    g = G.storage_form(ev, "d", ["d@int8"])
    assert g["verdict"] == "pass" and g["choice"] == "d@int8"  # advisory only: the choice stands
    assert g["held_out_check"]["status"] == "outside tolerance" and g["held_out_check"]["advisory"]


def test_partial_arm_and_unjudged_pools_do_not_decide():
    qs = REC + HUM
    a, b = table(qs, 0.4, 0.05)
    ev = ev_of(qs, {"hybrid": a, "bm25": b}, ops={"hybrid": {"status": "partial"}})
    g = G.g2(ev)
    assert g["verdict"] == "not decided" and not ev.has("hybrid")
    ev = ev_of(qs, {"hybrid": a, "bm25": b})
    ev.coverage = {"hybrid": {x["qid"]: True for x in qs}, "bm25": {x["qid"]: i != 3 for i, x in enumerate(qs)}}
    g = G.g2(ev)
    assert g["verdict"] == "not decided" and "judged coverage" in g["why"]
    ev.coverage["bm25"] = {x["qid"]: True for x in qs}
    assert G.g2(ev)["verdict"] == "pass"


def test_coverage_of_counts_gold_and_judged_records():
    qs = [{"qid": "a", "_sets": ["qs-g"], "gold": {"chunk_ids": ["g"]}},
          {"qid": "b", "_sets": ["qs-g", "core"], "gold": {"chunk_ids": []}}]
    runs = {"v": {"a": {"hits": [{"chunk_id": "g"}, {"chunk_id": "x"}]},
                  "b": {"hits": [{"chunk_id": f"r{i}"} for i in range(25)]}}}
    judged = {"a": {"x": 0}, "b": {f"r{i}": 1 for i in range(19)}}
    cov = G.coverage_of(runs, qs, judged)
    assert cov == {"v": {"a": True, "b": False}}  # G150 pools are 20 deep
    judged["b"]["r19"] = 0
    assert G.coverage_of(runs, qs, judged)["v"]["b"] is True


def test_g4_needs_a_human_origin_sign():
    qs = [q(i) for i in range(40)]
    big = {x["qid"]: {G.NDCG: 0.5} for x in qs}
    small = {x["qid"]: {G.NDCG: 0.4} for x in qs}
    g = G.g4(ev_of(qs, {"small": small, "big": big}), ["small", "big"])
    assert g["choice"] == "small" and g["comparisons"][0]["status"].startswith("not confirmed")
    g2 = G.g2(ev_of(qs, {"hybrid": big, "bm25": small}))
    assert g2["verdict"] == "not decided"


def test_g2_human_diff_of_zero_is_disagreement():
    qs = REC + HUM
    gains = {x["qid"]: (0.08 if x["origin"] == "llm" else 0.0) for x in qs}
    a, b = table(qs, 0.4, gains)
    g = G.g2(ev_of(qs, {"hybrid": a, "bm25": b}))
    assert g["verdict"] == "fail" and "0 counts as disagreement" in g["why"]


def test_gate_rows_show_units_and_largest_share():
    from paperparse_ext.findbench.report import gate_line
    a, b = table(REC + HUM, 0.4, 0.05)
    g = G.g2(ev_of(REC + HUM, {"hybrid": a, "bm25": b}))
    assert g["n"] == 60 and g["n_units"] == 60 and g["largest_share"] == pytest.approx(1 / 60)
    assert "| 60 / 60 / 0.02 |" in gate_line(g)
