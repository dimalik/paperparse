"""PKG-20261127-180: QS-C / G-a — citation-derived queries: hubs, multi-citation, list and short
sentences rejected; markers and the cited surname removed; the citing paper excluded; rewrites
resumable."""

from __future__ import annotations

import pytest
import sets_helpers as sh
from llm_helpers import fake_llm

from paperparse_ext.findbench import set_citation as sc
from paperparse_ext.findbench import sets_common as sc_common
from paperparse_ext.findbench.sets_common import DecisionLog


def test_candidates_reject_multi_short_list_and_keep_single(tmp_path_factory):
    c = sh.corpus(sh.shared_index(tmp_path_factory))
    cands, counts = sc.candidates(c)
    assert counts["kept"] == sh.N and counts["rejected_multi_cited"] == sh.N
    assert counts["rejected_short"] == sh.N and counts["rejected_list"] == sh.N
    for x in cands:
        i = next(k for k in range(1, sh.N + 1) if sh.pid(k) == x["citing"])
        assert x["cited"] == sh.pid(sh.nxt(i, 1)) and x["n_markers"] == 2
        for name in ("Lovelace", "Babbage", "Hopper", "["):  # co-author and the other entry's author removed
            assert name not in x["raw"]
        assert {"Lovelace", "Babbage", "Boole", "Hopper"} <= set(x["surnames"])
        assert x["raw"] == sh.single_clean(i)


def test_hub_is_rejected(tmp_path_factory, monkeypatch):
    c = sh.corpus(sh.shared_index(tmp_path_factory))
    monkeypatch.setattr(sc, "MAX_IN_DEGREE", 1)  # every paper here is cited by two corpus papers
    cands, counts = sc.candidates(c)
    assert cands == [] and counts["rejected_hub"] == 3 * sh.N  # the single, short and list sentences


def test_clean_sentence_rules():
    s = "As Smith et al. [12] showed (Smith et al., 2020), the widget scheduler beats random baselines."
    out = sc.clean_sentence(s, [(s.index("[12]"), s.index("[12]") + 4)], "smith")
    assert out == "As showed the widget scheduler beats random baselines."
    md = "  One. Two words here! Three?"
    assert [md[a:b] for a, b in sc.sentence_spans(md)] == ["One.", "Two words here!", "Three?"]


@pytest.mark.parametrize("sent,spans,names,expected", [
    ("Smith and Jones [1] showed that sparse adapters reduce memory.", [(16, 19)], ["Smith", "Jones"],
     "showed that sparse adapters reduce memory."),
    ("As shown by Devlin, Chang, Lee and Toutanova (2019), bidirectional pretraining helps.", [],
     ["Devlin", "Chang", "Lee", "Toutanova"], "As shown by bidirectional pretraining helps."),
    ("Generative approaches model pixels (Kingma & Welling, 2013; Goodfellow et al., 2014).", [(35, 84)],
     ["Kingma", "Welling", "Goodfellow"], "Generative approaches model pixels."),
    ("We follow He et al. [13], Ioffe & Szegedy [16] and Srivastava [14].", [(20, 24), (42, 46), (62, 66)],
     ["He", "Ioffe", "Szegedy", "Srivastava"], "We follow."),
    ("He et al.'s residual design [3] helps; he trains it.", [(28, 31)], ["He"],
     "residual design helps; he trains it."),
])
def test_clean_sentence_removes_coauthors_and_list_leftovers(sent, spans, names, expected):
    assert sc.clean_sentence(sent, spans, names) == expected


def test_overlapping_and_repeated_spans_are_merged():
    s = "Prior work [1, 2] matters."
    a = s.index("[1, 2]")
    assert sc.merge_spans([(a, a + 6), (a + 1, a + 2), (a, a + 6), (a + 4, a + 5)]) == [(a, a + 6)]
    assert sc.clean_sentence(s, [(a, a + 6), (a + 1, a + 2), (a, a + 6)], None) == "Prior work matters."
    assert sc.merge_spans([(0, 3), (3, 5), (7, 9)]) == [(0, 5), (7, 9)]


def test_author_surnames_from_reference_and_metadata():
    ref = "[4] A. Lovelace, B. Babbage, and G. Boole. Notes on engines. In Proc. X, 1843."
    assert sc.author_surnames(ref, [42, 58], ["Ada King-Noel"]) == ["Lovelace", "Babbage", "Boole", "King-Noel"]


def test_build_records_exclude_and_rewrite_resume(tmp_path_factory, tmp_path):
    c = sh.corpus(sh.shared_index(tmp_path_factory))
    log = DecisionLog(tmp_path / "d.jsonl")
    f = sh.fake()
    with fake_llm(f):
        recs, st = sc.build(c, 20261127, 10, log=log, profile="P", pool=sh.pool(f, tmp_path), model="M")
    assert len(recs) == 10 and st["rewritten"] == 10 and len(f.chat_calls) == 30  # rewrite + 2 answerability
    assert st["raw_answerable"] == {"true": 10}
    for q in recs:
        s = q["source"]
        assert q["origin"] == "citation" and q["variant_origin"] == {"rewritten": "llm"}
        assert q["exclude"] == {"paper_ids": [s["citing_paper_id"]], "citing_paper_ids": [s["citing_paper_id"]]}
        assert q["gold"]["paper_ids"] == [s["cited_paper_id"]] and s["paper_ids"] == [s["citing_paper_id"]]
        assert "rewritten" in q["variants"] and s["raw_answerable"] is True
        assert q["qid"] == sc_common.make_qid("qsc", s["citing_paper_id"], s["block_id"], s["sentence_index"],
                                              s["cited_paper_id"])
        assert set(q["ease"]) >= {"containment", "longest_ngram", "title_share", "variants"}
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


def test_rewrite_not_answerable_is_left_out_and_raw_flag_reported(tmp_path_factory, tmp_path):
    from llm_helpers import FakeChat
    c = sh.corpus(sh.shared_index(tmp_path_factory))

    def ans(user, attempt):
        if "Is this paper a good answer to the request" in user:
            return {"answers": "which work shows" not in user}  # the rewrite fails, the raw sentence passes
        return sh.answer(user, attempt)

    f = FakeChat(answer=ans)
    with fake_llm(f):
        recs, st = sc.build(c, 20261127, 10, log=DecisionLog(tmp_path / "d.jsonl"), profile="P",
                            pool=sh.pool(f, tmp_path), model="M")
    assert all(q["variants"] == {} for q in recs) and st["rewrite_dropped"] == {"not_answerable": 10}
    assert st["raw_answerable"] == {"true": 10}


def test_rewrite_naming_an_author_is_refused():
    assert "author" in sc.check_rewrite("which paper by Babbage shows memory savings for widget models?", "T",
                                        ["Babbage"])
    assert sc.check_rewrite("which paper shows memory savings for large widget models?", "T", ["Babbage"]) is None


@pytest.mark.parametrize("sent,spans,names,expected", [
    ("We compare accuracy, recall, and precision of He et al. [3] on cats, dogs, and birds.", [(56, 59)], ["He"],
     "We compare accuracy, recall, and precision of on cats, dogs, and birds."),
    ("Sparse adapters, and widget routing, reduce memory and latency [4] on many tasks.", [(63, 66)], ["Smith"],
     "Sparse adapters, and widget routing, reduce memory and latency on many tasks."),
    ("BERT<sup>12</sup> improves results, and RoBERTa<sup>3,4</sup> follows.", [], [],
     "BERT improves results, and RoBERTa follows."),
])
def test_connectors_collapse_only_next_to_removals(sent, spans, names, expected):
    assert sc.clean_sentence(sent, spans, names) == expected


def test_no_title_span_reads_only_authors_head_and_arxiv_authors():
    assert sc.author_surnames("AND SO ON, THE BOOK OF THINGS 2019", None, (), None) == []
    assert sc.author_surnames("[7] Some Random Words Here. 2019", None, ["Ada Lovelace"], "babbage") == [
        "Babbage", "Lovelace"]
    assert "And" not in sc.author_surnames("A. Smith AND B. Jones. Title. 2019", [26, 32], (), None)
