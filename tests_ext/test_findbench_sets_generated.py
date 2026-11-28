"""PKG-20261127-180: QS-G — the ported generator over the index: counts per type, category quotas,
filters (deterministic, overlap → one regeneration, answerability, title + abstract), resumable
decisions (a second run asks nothing)."""

from __future__ import annotations

import sets_helpers as sh
from llm_helpers import FakeChat, fake_llm

from paperparse_ext.findbench import set_generated as sg
from paperparse_ext.findbench.sets_common import DecisionLog

COUNTS = sh.SMALL_SIZES["gen_types"]


def _build(c, tmp, fake):
    with fake_llm(fake):
        return sg.build(c, 20261127, counts=COUNTS, log=DecisionLog(tmp / "d.jsonl"), profile="P",
                        pool=sh.pool(fake, tmp), model="Qwen/Qwen3.8-27B")


def test_types_counts_records_and_resume(tmp_path_factory, tmp_path):
    c = sh.corpus(sh.shared_index(tmp_path_factory))
    f = sh.fake()
    recs, st = _build(c, tmp_path, f)
    by = {}
    for q in recs:
        by.setdefault(q["type"], []).append(q)
    assert {t: len(v) for t, v in by.items()} == COUNTS
    for q in recs:
        assert q["origin"] == "llm" and q["source"]["model"] == "Qwen/Qwen3.8-27B" and q["target"] == sg.TYPE_TARGET[q["type"]]
        assert q["source"]["prompt_sha256"] == sg.PROMPT_SHA[q["source"]["prompt"]] and q["overlap"] <= 0.6
    for q in by["T1"]:
        pair = next(x for x in by["T2"] if x["qid"] == q["paired_qid"])
        assert pair["gold"] == q["gold"]
    for q in by["T3"]:
        assert q["gold"]["value"] not in q["query"]
    per = {}
    for q in recs:
        if q["type"] != "T1":
            per[q["gold"]["paper_ids"][0]] = per.get(q["gold"]["paper_ids"][0], 0) + 1
    assert max(per.values()) <= 3
    n_calls = len(f.chat_calls)
    assert n_calls > 0
    f2 = sh.fake()
    again, _ = _build(c, tmp_path, f2)
    assert again == recs and f2.calls == []  # no request at all, not even GET /models


def test_overlap_triggers_one_regeneration_then_drop(tmp_path_factory, tmp_path, monkeypatch):
    c = sh.corpus(sh.shared_index(tmp_path_factory))
    monkeypatch.setattr(sg, "OVERLAP_MAX", 0.05)  # the copied words always exceed it
    calls = {"n": 0}

    def ans(user, attempt):
        if "Write one question that a researcher would ask" in user:
            calls["n"] += 1
            text = user.split("Passage:\n", 1)[1].split("\n\nWrite one question", 1)[0]
            return {"query": " ".join(text.split()[:30])}  # copies the passage
        return sh.answer(user, attempt)

    f = FakeChat(answer=ans)
    with fake_llm(f):
        recs, st = sg.build(c, 20261127, counts={"T2": 1}, log=DecisionLog(tmp_path / "d.jsonl"), profile="P",
                            pool=sh.pool(f, tmp_path), model="M")
    assert recs == [] and st["types"]["T2"]["dropped"]["overlap"] >= 1
    regen = [b for _, b, _ in f.chat_calls if "Your previous answer was rejected" in b["messages"][1]["content"]]
    assert regen and "word overlap" in regen[0]["messages"][1]["content"]
    assert calls["n"] == 2 * st["types"]["T2"]["dropped"]["overlap"]


def test_title_abstract_answerable_drops(tmp_path_factory, tmp_path):
    c = sh.corpus(sh.shared_index(tmp_path_factory))

    def ans(user, attempt):
        if "from the title and abstract alone" in user:
            return {"answers": True}
        return sh.answer(user, attempt)

    f = FakeChat(answer=ans)
    with fake_llm(f):
        recs, st = sg.build(c, 20261127, counts={"T2": 2, "T5": 1, "T6": 1}, log=DecisionLog(tmp_path / "d.jsonl"),
                            profile="P", pool=sh.pool(f, tmp_path), model="M")
    assert [q["type"] for q in recs] == ["T6"]  # T2 and T5 are answerable from title + abstract: dropped
    assert st["types"]["T2"]["dropped"]["title_abstract"] >= 2


def test_check_query_and_quotas():
    assert sg.check_query("T1", "one two three") is None
    assert "words" in sg.check_query("T1", "one two three four five six")
    assert "value" in sg.check_query("T3", "results for x on y with score 27.4 here", ["27.4"])
    assert "table number" in sg.check_query("T3", "results in table 2 for widgets on benchmark data", ["1.0"])
    assert "LaTeX" in sg.check_query("T7", "the formula $E=mc^2$ for widget energy please")
    assert "title" in sg.check_query("T2", "what does Widget study 1 say about sparse adapters", (), "Widget study 1")
    assert sg.category_quotas(100, {"cs.CL": 0.5, "cs.LG": 0.495, "math.AG": 0.005}) == {"cs.CL": 50, "cs.LG": 50,
                                                                                        "math.AG": 0}
    assert sg.category_quotas(10, {"cs.CL": 0.98, "hep-th": 0.02}) == {"cs.CL": 10, "hep-th": 5}
    assert sg.type_counts(700) == sg.TYPE_COUNTS and sum(sg.TYPE_COUNTS.values()) == 700
