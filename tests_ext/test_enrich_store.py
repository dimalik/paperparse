import json
import shutil
import sqlite3

import pytest
from enrich_helpers import PID_A, PID_B, RESULTS, SHA_A, SHA_B, example_record, make_corpus, manifest_ok

from paperparse_ext.enrich import store
from paperparse_ext.enrich.cli import main

PROF_A = "enrich-v1__hosted-openrouter-test-model-a"
PROF_B = "enrich-v1__hosted-openrouter-test-model-b"


@pytest.fixture
def corpus(tmp_path):
    return make_corpus(tmp_path, (SHA_A, SHA_B))


def run(capsys, corpus, *args):
    code = main(["--corpus", str(corpus), *args])
    return code, json.loads(capsys.readouterr().out)


def write(tmp_path, name, rec):
    p = tmp_path / name
    p.write_text(json.dumps(rec), encoding="utf-8")
    return str(p)


def rec_with_ungrounded(pid=PID_A, **kw):
    r = example_record(pid, **kw)
    r["facts"].append({"task": "grammatical error correction", "metric": "F0.5", "value": "99.9",
                       "quote": "Ours reaches 99.9 F0.5", "locator": {"block_id": "p001-b013"}})
    r["meta"]["methods"] = [{"name": "magic", "evidence": [{"id": "b:p001-b013", "quote": "not there"}]}]
    return r


def test_put_writes_file_sets_profile_indexes_grounded_only(tmp_path, corpus, capsys):
    code, out = run(capsys, corpus, "put", write(tmp_path, "a.json", rec_with_ungrounded()))
    assert code == 0 and out["current"] == PROF_A
    f = corpus / "enrich" / PID_A / f"{PROF_A}.json"
    stored = json.loads(f.read_text())
    assert stored["profile_id"] == PROF_A and len(stored["bundle_sha256"]) == 64
    assert [x["grounded"] for x in stored["facts"]] == [True, False]
    assert {"id", "page", "value_num", "norms", "checks", "grounded"} <= set(stored["facts"][0])
    assert json.loads((corpus / "enrich" / "profile.json").read_text()) == {"current": PROF_A}
    code, out = run(capsys, corpus, "facts", "--task", "grammatical error correction")
    assert [x["fact_id"] for x in out["facts"]] == [f"{PID_A}:f001"]
    assert out["facts"][0]["object_id"] == RESULTS and out["facts"][0]["row"] == 3 and out["facts"][0]["page"] == 2
    con = sqlite3.connect(corpus / "enrich.sqlite")
    assert con.execute("SELECT COUNT(*) FROM fact").fetchone()[0] == 1
    assert con.execute("SELECT value FROM meta WHERE key='schema'").fetchone()[0] == "paperparse-enrich-index/1"
    con.close()
    _, out = run(capsys, corpus, "facets", "--kind", "method")
    assert out["facets"] == []
    _, out = run(capsys, corpus, "facets", "--kind", "keyword")
    assert {x["norm"] for x in out["facets"]} == {"grammatical error correction", "gec"}
    _, out = run(capsys, corpus, "facets", "--kind", "dataset", "--match", "widget")
    assert out["facets"] == [{"norm": "widgetset", "name": "WidgetSet", "papers": 1}]
    _, out = run(capsys, corpus, "papers", "--facet", "language=it", "--facet", "task=Grammatical Error Correction")
    assert out["papers"] == [PID_A]
    _, out = run(capsys, corpus, "papers", "--facet", "method=magic")
    assert out["papers"] == []
    _, out = run(capsys, corpus, "facts", "--text", "Ours", "--language", "it")
    assert len(out["facts"]) == 1
    code, out = run(capsys, corpus, "get", PID_A[:6])
    assert code == 0 and out["stats"]["facts_grounded"] == 1


def test_put_unknown_paper_and_invalid_record(tmp_path, corpus, capsys):
    code, out = run(capsys, corpus, "put", write(tmp_path, "x.json", example_record("f" * 16)))
    assert code == 3 and out["stored"] == []
    bad = example_record()
    bad["facts"][0].pop("quote")
    code, out = run(capsys, corpus, "put", write(tmp_path, "good.json", example_record()),
                    write(tmp_path, "bad.json", bad))
    assert code == 2 and "facts[0].quote: required string" in out["errors"][0]["errors"]
    assert not (corpus / "enrich").exists() and not (corpus / "enrich.sqlite").exists()


def test_validate_command(tmp_path, corpus, capsys):
    bad = example_record()
    bad["meta"]["paper_type"] = "essay"
    code, out = run(capsys, corpus, "validate", write(tmp_path, "g.json", example_record()),
                    write(tmp_path, "b.json", bad))
    assert code == 1
    assert out["files"][0]["errors"] == [] and out["files"][0]["stats"]["facts_grounded"] == 1
    assert out["files"][1]["errors"] and out["files"][1]["stats"] is None
    assert not (corpus / "enrich").exists()


def test_two_profiles_use_and_rebuild(tmp_path, corpus, capsys):
    a = example_record()
    b = example_record(model="hosted:openrouter:test/model-b")
    b["facts"][0].update(dataset="OtherSet", value="60.4", quote="**61.2** | 60.4",
                         locator={"object_id": RESULTS, "row": 3, "col": 2})
    run(capsys, corpus, "put", write(tmp_path, "a.json", a), write(tmp_path, "a2.json", example_record(PID_B)))
    run(capsys, corpus, "put", write(tmp_path, "b.json", b))
    assert sorted(p.name for p in (corpus / "enrich" / PID_A).iterdir()) == [f"{PROF_A}.json", f"{PROF_B}.json"]
    _, out = run(capsys, corpus, "facts", "--paper", PID_A)
    assert [x["value"] for x in out["facts"]] == ["61.2"]
    _, st = run(capsys, corpus, "status")
    assert st["enriched"] == {PROF_A: 2, PROF_B: 1} and st["missing"] == [] and st["stale"] == []
    code, out = run(capsys, corpus, "use", PROF_B)
    assert code == 0 and out["indexed"] == 1
    _, out = run(capsys, corpus, "facts")
    assert [(x["paper_id"], x["value"], x["dataset"]) for x in out["facts"]] == [(PID_A, "60.4", "OtherSet")]
    _, st = run(capsys, corpus, "status")
    assert st["missing"] == [PID_B]
    code, _ = run(capsys, corpus, "use", "no-such-profile")
    assert code == 3
    run(capsys, corpus, "use", PROF_A)
    queries = [("facts",), ("facets", "--kind", "task"), ("facets", "--kind", "keyword"),
               ("papers", "--facet", "dataset=widgetset")]
    before = [run(capsys, corpus, *q)[1] for q in queries]
    (corpus / "enrich.sqlite").unlink()
    code, out = run(capsys, corpus, "rebuild")
    assert code == 0 and out["indexed"] == 2
    assert [run(capsys, corpus, *q)[1] for q in queries] == before


def test_status_stale_after_bundle_change(tmp_path, corpus, capsys):
    run(capsys, corpus, "put", write(tmp_path, "a.json", example_record()))
    assert manifest_ok(corpus)
    _, st = run(capsys, corpus, "status")
    assert st["bundles"] == 2 and st["stale"] == [] and st["missing"] == [PID_B]
    pj = corpus / "papers" / PID_A / "paper.json"
    d = json.loads(pj.read_text())
    d["blocks"][0]["md"] += " changed"
    pj.write_text(json.dumps(d))
    _, st = run(capsys, corpus, "status")
    assert st["stale"] == [PID_A]


def test_aliases(tmp_path, corpus, capsys):
    (corpus / "enrich").mkdir()
    (corpus / "enrich" / "aliases.json").write_text(json.dumps({"task": {"gec": "grammatical error correction"}}))
    r = example_record(PID_B)
    r["facts"][0]["task"] = "GEC"
    r["meta"]["tasks"][0]["name"] = "GEC"
    run(capsys, corpus, "put", write(tmp_path, "a.json", example_record()), write(tmp_path, "b.json", r))
    _, x = run(capsys, corpus, "facts", "--task", "GEC")
    _, y = run(capsys, corpus, "facts", "--task", "Grammatical Error Correction")
    assert x == y and len(x["facts"]) == 2
    _, out = run(capsys, corpus, "facets", "--kind", "task")
    assert out["facets"][0]["norm"] == "grammatical error correction" and out["facets"][0]["papers"] == 2
    _, out = run(capsys, corpus, "papers", "--facet", "task=gec")
    assert out["papers"] == [PID_A, PID_B]


def test_render_and_paper_resolution(tmp_path, capsys):
    corpus = make_corpus(tmp_path, (SHA_A, "a1b0" + "0" * 60))
    code, out = run(capsys, corpus, "render", PID_A, "--max-chars", "300")
    assert code == 0 and out["paper_id"] == PID_A and out["text"].endswith("[truncated]")
    code, out = run(capsys, corpus, "render", PID_A, "--table", RESULTS)
    assert code == 0 and "r3 | c0: Ours" in out["text"]
    code, out = run(capsys, corpus, "render", "a1")
    assert code == 2 and len(out["error"]["candidates"]) == 2
    code, _ = run(capsys, corpus, "render", "ffff")
    assert code == 3
    code, _ = run(capsys, corpus, "render", PID_A, "--table", "p9-b9")
    assert code == 3
    code, _ = run(capsys, corpus, "facts", "--text", "\"unbalanced")
    assert code == 2


def test_store_api_and_no_bundle_change(tmp_path, corpus):
    before = {p: p.read_bytes() for p in (corpus / "papers").rglob("*") if p.is_file()}
    rec = store.put(corpus, rec_with_ungrounded())
    assert store.get(corpus, PID_A) == json.loads(json.dumps(rec))
    assert store.facts(corpus, language="it", metric="f0.5")[0]["is_own"] is True
    with pytest.raises(store.StoreError) as e:
        store.get(corpus, PID_B)
    assert e.value.exit_code == 3
    store.rebuild(corpus)
    shutil.rmtree(corpus / "enrich" / PID_A)
    assert store.rebuild(corpus)["indexed"] == 0
    assert {p: p.read_bytes() for p in (corpus / "papers").rglob("*") if p.is_file()} == before
    assert manifest_ok(corpus)
