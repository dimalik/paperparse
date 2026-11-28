"""PKG-20261127-180: QS-C / G-a — citation-derived queries: hubs, multi-citation, list and short
sentences rejected; markers and the cited surname removed; the citing paper excluded; rewrites
resumable."""

from __future__ import annotations

import sets_helpers as sh
from llm_helpers import fake_llm

from paperparse_ext.findbench import set_citation as sc
from paperparse_ext.findbench.sets_common import DecisionLog


def test_candidates_reject_multi_short_list_and_keep_single(tmp_path_factory):
    c = sh.corpus(sh.shared_index(tmp_path_factory))
    cands, counts = sc.candidates(c)
    assert counts["kept"] == sh.N and counts["rejected_multi_cited"] == sh.N
    assert counts["rejected_short"] == sh.N and counts["rejected_list"] == sh.N
    for x in cands:
        i = next(k for k in range(1, sh.N + 1) if sh.pid(k) == x["citing"])
        assert x["cited"] == sh.pid(sh.nxt(i, 1)) and x["n_markers"] == 1
        assert "[" not in x["raw"] and "Lovelace" not in x["raw"] and "lovelace" not in x["raw"].lower()
        assert x["raw"] == sh.single(i).replace("Lovelace [1] ", "")


def test_hub_is_rejected(tmp_path_factory, monkeypatch):
    c = sh.corpus(sh.shared_index(tmp_path_factory))
    monkeypatch.setattr(sc, "MAX_IN_DEGREE", 1)  # every paper here is cited by two corpus papers
    cands, counts = sc.candidates(c)
    assert cands == [] and counts["rejected_hub"] == 3 * sh.N  # the single, short and list sentences


def test_clean_sentence_rules():
    s = "As Smith et al. [12] showed (Smith et al., 2020), the widget scheduler beats random baselines."
    out = sc.clean_sentence(s, [(s.index("[12]"), s.index("[12]") + 4)], "smith")
    assert out == "As showed, the widget scheduler beats random baselines."
    md = "  One. Two words here! Three?"
    assert [md[a:b] for a, b in sc.sentence_spans(md)] == ["One.", "Two words here!", "Three?"]


def test_build_records_exclude_and_rewrite_resume(tmp_path_factory, tmp_path):
    c = sh.corpus(sh.shared_index(tmp_path_factory))
    log = DecisionLog(tmp_path / "d.jsonl")
    f = sh.fake()
    with fake_llm(f):
        recs, st = sc.build(c, 20261127, 10, log=log, profile="P", pool=sh.pool(f, tmp_path), model="M")
    assert len(recs) == 10 and st["rewritten"] == 10 and len(f.chat_calls) == 10
    for q in recs:
        s = q["source"]
        assert q["origin"] == "citation" and q["variant_origin"] == {"rewritten": "llm"}
        assert q["exclude"] == {"paper_ids": [s["citing_paper_id"]], "citing_paper_ids": [s["citing_paper_id"]]}
        assert q["gold"]["paper_ids"] == [s["cited_paper_id"]] and s["paper_ids"] == [s["citing_paper_id"]]
        assert "rewritten" in q["variants"]
    f2 = sh.fake()
    with fake_llm(f2):
        again, _ = sc.build(c, 20261127, 10, log=DecisionLog(tmp_path / "d.jsonl"), profile="P",
                            pool=sh.pool(f2, tmp_path), model="M")
    assert again == recs and f2.calls == []


def test_rewrite_containing_the_title_is_retried_then_left_out(tmp_path_factory, tmp_path):
    c = sh.corpus(sh.shared_index(tmp_path_factory))

    def ans(user, attempt):
        return {"query": "find " + sh.title(5) + " for me now please"}  # always names some corpus title

    from llm_helpers import FakeChat
    f = FakeChat(answer=lambda u, a: ans(u, a))
    cited_titles = {c.papers[x]["title"] for x in c.papers}
    assert sh.title(5) in cited_titles
    with fake_llm(f):
        recs, st = sc.build(c, 20261127, 10, log=DecisionLog(tmp_path / "d.jsonl"), profile="P",
                            pool=sh.pool(f, tmp_path), model="M")
    leaked = [q for q in recs if c.papers[q["gold"]["paper_ids"][0]]["title"] == sh.title(5)]
    assert leaked and all("rewritten" not in q["variants"] for q in leaked)
    assert st["rewrite_dropped"]["title"] == len(leaked)
