"""PKG-182: find_results — tuples (aliases, language via headers, all systems per table) and the rows path."""

import io
import json
from contextlib import redirect_stdout

from enrich_helpers import PID_A, SHA_A, SHA_B
from llm_helpers import URL, FakeChat
from results_helpers import LANG_TABLE, PID_LANG, add_doc, facts_answer, lang_doc, put_lang as _put_lang

from paperparse_ext.corpus import cli as corpus_cli
from paperparse_ext.corpus.bundle import bundle_dirs, db_path
from paperparse_ext.corpus.chunker import RichConfig, chunk_paper
from paperparse_ext.corpus.db import index_paper, open_db
from paperparse_ext.corpus.results import NOTE, find_results, language_matches
from paperparse_ext.enrich import prompt_facts as pf
from paperparse_ext.enrich import store
from paperparse_ext.enrich.run import run_facts
from paperparse_ext.enrich.tables import grid

def _corpus(tmp_path):
    corpus = tmp_path / "corpus"
    add_doc(corpus, tmp_path, lang_doc(SHA_B), "lang")
    from enrich_helpers import make_enrich_doc
    add_doc(corpus, tmp_path, make_enrich_doc(SHA_A), "a")
    st = open_db(db_path(corpus))  # an index with table rows (rich records)
    try:
        for b in bundle_dirs(corpus):
            doc = json.loads((b / "paper.json").read_text())
            index_paper(st, chunk_paper(doc, rich=RichConfig()))
    finally:
        st.close()
    return corpus


def test_language_code_matches_the_italian_column_with_task_alias(tmp_path):
    corpus = _corpus(tmp_path)
    _put_lang(corpus)
    (corpus / "enrich" / "aliases.json").write_text(json.dumps({"task": {"gec": "grammatical error correction"}}))
    store.rebuild(corpus)
    out = find_results(corpus, task="gec", language="it")
    assert out["path"] == "tuples" and out["note"] == NOTE and "rows" not in out
    assert [(f["col_header"], f["system"], f["value"]) for f in out["facts"]] == [("Italian", "Baseline", "35.2"),
                                                                               ("Italian", "GECToR", "47.9")]
    f = out["facts"][0]
    assert f["task"] == "grammatical error correction" and f["table_id"] == LANG_TABLE and f["paper_id"] == PID_LANG
    assert f["label_source"] == "stated" and f["title"] == "Synthetic Paper on Widgets" and f["quote"] == "35.2"
    both = find_results(corpus, task="gec", language="Italian", rows_too=True)
    assert both["n"] == 2 and both["rows"]["hits"]
    assert find_results(corpus, task="gec", language="en")["n"] == 2
    assert find_results(corpus, task="gec", system="gector")["n"] == 2  # all languages of the system


def test_no_tuple_falls_back_to_rows_with_matching_rows(tmp_path):
    corpus = _corpus(tmp_path)
    _put_lang(corpus)
    out = find_results(corpus, task="named entity recognition", dataset="WidgetSet")
    assert out["path"] == "rows" and out["n"] == 0 and out["note"] == NOTE
    hits = out["rows"]["hits"]
    assert hits and hits[0]["table_id"] and out["rows"]["lists"] == ["row-bm25", "chunk-bm25"]
    out2 = find_results(corpus, task="gec", language="it")  # no alias file here: no tuple, rows
    assert out2["path"] == "rows" and out2["rows"]["query"] == "gec it italian"
    assert any(r["row"] is not None for h in out2["rows"]["hits"] for r in h["rows"])


def test_only_grounded_tuples_are_found(tmp_path):
    corpus = _corpus(tmp_path)
    doc, _ = store.load_doc(corpus, PID_LANG)
    g = grid(next(x for x in doc["tables"] if x["id"] == LANG_TABLE))
    bad = {"row": 2, "col": 2, "value": "48.9", "metric": "F0.5", "task": "grammatical error correction",
           "dataset": "", "language": "", "split": "", "system": "GECToR", "is_own": None, "row_header": "GECToR",
           "col_header": "Italian"}
    store.put(corpus, pf.make_record(PID_LANG, pf.to_facts({"object_id": LANG_TABLE, "grid": g}, {"facts": [bad]}),
                                     pf.profile("m"), None))
    out = find_results(corpus, task="grammatical error correction")
    assert out["path"] == "rows" and out["n"] == 0


def test_no_enrich_index_is_rows_with_note(tmp_path):
    corpus = _corpus(tmp_path)
    out = find_results(corpus, task="grammatical error correction")
    assert out["path"] == "rows" and out["tuples"]["unavailable"] and out["note"] == NOTE


def test_language_rules():
    assert language_matches({"col_header": "IT"}, {"italian"}, {"it"})
    assert language_matches({"dataset": "WMT14 en-it"}, {"italian"}, {"it"})
    assert not language_matches({"row_header": "it works"}, {"italian"}, {"it"})
    assert language_matches({"n_language": "it"}, set(), {"it"})


def test_cli_and_order_by_year(tmp_path):
    corpus = _corpus(tmp_path)
    _put_lang(corpus)
    f = FakeChat(answer=lambda user, attempt: facts_answer(user))
    run_facts(corpus, endpoints=[URL], model_name="m", workers=1, transport=f, paper_ids=[PID_A])
    st = open_db(db_path(corpus))
    try:
        st.set_attrs([{"paper_id": PID_A, "arxiv_id": "2401.00001", "year": 2024},
                      {"paper_id": PID_LANG, "arxiv_id": "2301.00001", "year": 2023}])
    finally:
        st.close()
    # the facts pass replaced the hand-put profile's tuples only if it is the same profile; both are facts-v1__m
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = corpus_cli.main(["find-results", "--corpus", str(corpus), "--task", "x", "-k", "3"])
    out = json.loads(buf.getvalue())
    assert rc == 0 and out["path"] == "rows" and out["note"] == NOTE
    rec = store.get(corpus, PID_A, "facts-v1__m")
    assert rec["stats"]["facts_grounded"] == 48
    # give the fixture tuples a task through the alias file: every tuple of both papers, newest paper first
    (corpus / "enrich" / "aliases.json").write_text(json.dumps({"task": {"": "results"}}))
    store.rebuild(corpus)
    res = find_results(corpus, task="results", k=100)
    years = [x["year"] for x in res["facts"]]
    assert res["path"] == "tuples" and years == sorted(years, reverse=True) and years[0] == 2024
    assert res["facts"][0]["arxiv_id"] == "2401.00001"


def test_task_is_optional(tmp_path):
    import pytest
    corpus = _corpus(tmp_path)
    _put_lang(corpus)
    out = find_results(corpus, metric="F0.5", language="it")
    assert out["path"] == "tuples" and [f["system"] for f in out["facts"]] == ["Baseline", "GECToR"]
    assert out["tuples"]["normalised"]["task"] is None
    assert find_results(corpus, system="GECToR", language="English")["n"] == 1
    assert find_results(corpus, task="grammatical error correction", metric="BLEU")["path"] == "rows"
    with pytest.raises(ValueError):
        find_results(corpus, language="it")


def test_legacy_index_never_gives_tuples(tmp_path):
    """B4: facts of an old single-profile index (loosely grounded, source NULL) never reach the tuples path."""
    from enrich_helpers import example_record
    corpus = _corpus(tmp_path)
    rec = example_record(PID_A)
    store.put(corpus, rec)  # a meta-profile record with a (ground-only) fact
    assert store.facts(corpus, task="grammatical error correction")  # it is in the fact table …
    out = find_results(corpus, task="grammatical error correction")
    assert out["path"] == "rows" and out["n"] == 0  # … but never shown as a strict tuple
    assert "no facts profile is current" in out["tuples"]["unavailable"]


def test_profile_file_and_database_must_agree(tmp_path):
    corpus = _corpus(tmp_path)
    _put_lang(corpus)
    assert store.db_facts_profile(corpus) == "facts-v1__m"
    p = corpus / "enrich" / "profile.json"
    d = json.loads(p.read_text())
    p.write_text(json.dumps({**d, "current_facts": "facts-v1__other"}))  # published, never committed
    out = find_results(corpus, metric="F0.5")
    assert out["path"] == "rows" and "belongs to 'facts-v1__m'" in out["tuples"]["unavailable"]


def test_tuple_fields_system_in_sql_and_capped_note(tmp_path, monkeypatch):
    from paperparse_ext.corpus import results as R
    corpus = _corpus(tmp_path)
    _put_lang(corpus)
    out = find_results(corpus, system="GECToR")
    f = out["facts"][0]
    assert [x["system"] for x in out["facts"]] == ["GECToR", "GECToR"]
    assert f["row_labels"] == ["GECToR"] and f["col_path"] == ["English"] and f["is_own_status"] == "unverified"
    assert f["label_source"] == "stated"
    rows = store.facts_matching(corpus, n_system="gector")
    assert len(rows) == 2 and {r["n_system"] for r in rows} == {"gector"}
    monkeypatch.setattr(R, "MAX_TUPLES", 2)
    out = find_results(corpus, metric="F0.5")
    assert out["tuples"]["capped"] and "capped" in out["note"] and out["note"].startswith(NOTE)
