"""findbench corpus / query generation / review (PKG-151). Offline: fake Qwen transport, fake runner."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import pytest
from corpus_helpers import make_doc

from paperparse_ext.corpus.chunker import chunk_paper
from paperparse_ext.corpus.db import index_paper, open_db
from paperparse_ext.findbench import corpus as fc
from paperparse_ext.findbench.generate import (Generator, candidates, check_query, eligible_cells, load_corpus,
                                               norm_value, overlap, parse_grid, sampling_order, sig_chars,
                                               validate_file, validate_record, value_leaks, value_variants)
from paperparse_ext.findbench.qwen import Qwen
from paperparse_ext.findbench.review import COLUMNS, apply_review, read_queries, write_sheet

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------- corpus selection / guard


def _pairs(tmp_path: Path, papers: dict[str, list[str]]) -> tuple[Path, list[dict]]:
    folds = tmp_path / "work" / "folds"
    entries = []
    for paper, versions in papers.items():
        for v in versions:
            p = folds / "pdfs" / paper / f"{v}.pdf"
            p.parent.mkdir(parents=True, exist_ok=True)
            data = f"%PDF {paper} {v}".encode()
            p.write_bytes(data)
            entries.append({"fold": "A", "paper": paper, "pdf": v, "sha256": hashlib.sha256(data).hexdigest(),
                            "path": f"folds/pdfs/{paper}/{v}.pdf"})
    (folds / "pairs.json").write_text(json.dumps({"summary": {}, "pairs": entries}))
    return folds, entries


def test_select_prefers_venue_one_per_paper(tmp_path):
    _, entries = _pairs(tmp_path, {"a": ["arxiv", "venue"], "b": ["arxiv"], "c": ["venue", "arxiv"]})
    sel = fc.select_pdfs(entries)
    assert [(e["paper"], e["pdf"]) for e in sel] == [("a", "venue"), ("b", "arxiv"), ("c", "venue")]


def test_real_pairs_select_one_version_per_work():
    if not fc.PAIRS.is_file():
        pytest.skip("fold file not on this machine")
    pairs = fc.load_pairs()
    sel = fc.select_pdfs(pairs)
    assert len(sel) == len({p["paper"] for p in pairs})
    both = {p["paper"] for p in pairs if p["pdf"] == "venue"}
    assert all(e["pdf"] == "venue" for e in sel if e["paper"] in both)


def test_guard_rejects_outside_path_and_sha_mismatch(tmp_path):
    folds, entries = _pairs(tmp_path, {"a": ["arxiv"], "b": ["arxiv"]})
    allowed = {e["sha256"] for e in entries}
    assert fc.guard_pdf(entries[0], folds, allowed).name == "arxiv.pdf"
    outside = tmp_path / "work" / "blind" / "x.pdf"
    outside.parent.mkdir(parents=True)
    outside.write_bytes(b"%PDF a arxiv")
    with pytest.raises(fc.GuardError, match="not under"):
        fc.guard_pdf({**entries[0], "path": "blind/x.pdf"}, folds, allowed)
    with pytest.raises(fc.GuardError, match="not under"):
        fc.guard_pdf({**entries[0], "path": "folds/pdfs/../../blind/x.pdf"}, folds, allowed)
    (folds / "pdfs" / "b" / "arxiv.pdf").write_bytes(b"tampered")
    with pytest.raises(fc.GuardError, match="sha256"):
        fc.guard_pdf(entries[1], folds, allowed)
    with pytest.raises(fc.GuardError, match="sha256"):  # listed sha, but not in the allowed set
        fc.guard_pdf(entries[0], folds, set())


def test_build_corpus_fails_the_guarded_paper_and_never_parses_it(tmp_path):
    folds, entries = _pairs(tmp_path, {"a": ["arxiv"], "b": ["venue"]})
    (folds / "pdfs" / "b" / "venue.pdf").write_bytes(b"tampered")
    raw = tmp_path / "raw"
    for e in entries:
        (raw / e["paper"] / e["pdf"]).mkdir(parents=True)
    calls = []

    class Res:
        returncode, stdout, stderr = 0, json.dumps({"added": [], "errors": []}), ""

    def runner(cmd):
        calls.append(cmd)
        if "parse" in cmd:
            o = Path(cmd[cmd.index("-o") + 1])
            o.mkdir(parents=True, exist_ok=True)
            doc = make_doc()
            (o / f"{Path(cmd[cmd.index('parse') + 1]).stem}.json").write_text(json.dumps(doc))
        return Res()

    man = fc.build_corpus(out=tmp_path / "v0", pairs_path=folds / "pairs.json", folds=folds, raw=raw,
                          parses=tmp_path / "parses", corpus=tmp_path / "corpus", runner=runner, log=lambda s: None)
    by = {p["work"]: p for p in man["papers"]}
    assert "sha256" in by["b"]["error"] and by["b"]["paper_id"] is None
    assert by["a"]["error"] is None and by["a"]["paper_id"]
    parsed = [c for c in calls if "parse" in c]
    assert len(parsed) == 1 and str(folds / "pdfs" / "a" / "arxiv.pdf") in parsed[0]
    add = [c for c in calls if "add" in c]
    assert add and "--no-embed" in add[0]
    assert json.loads((tmp_path / "v0" / "corpus.json").read_text())["schema"] == "findbench-corpus/1"


def test_missing_transcripts_is_an_error_not_a_server_parse(tmp_path):
    folds, entries = _pairs(tmp_path, {"a": ["arxiv"]})
    calls = []
    man = fc.build_corpus(out=tmp_path / "v0", pairs_path=folds / "pairs.json", folds=folds, raw=tmp_path / "raw",
                          parses=tmp_path / "parses", corpus=tmp_path / "corpus",
                          runner=lambda c: calls.append(c), log=lambda s: None)
    assert "transcript" in man["papers"][0]["error"] and not calls


# ---------------------------------------------------------------------------- values, grid, filters


@pytest.mark.parametrize("raw,want", [("**74.3**", "74.3"), ("74.3%", "74.3"), ("−0.912", "-0.912"),
                                      ("1,024", "1,024"), ("$\\mathbf{88.1}$", "88.1"), (" _12.5_ ", "12.5"),
                                      ("\\textbf{\\mathbf{3.14}}", "3.14")])
def test_norm_value(raw, want):
    assert norm_value(raw) == want


def test_value_variants_and_significance():
    assert value_variants("1,024") == ["1,024", "1024"]
    assert value_variants("**74.3**") == ["74.3"]
    assert [sig_chars(v) for v in ("74.3", "0.912", "1,024", "5", "0.9", "12", "100")] == [3, 3, 4, 1, 1, 2, 3]


GRID = """Table 2: Accuracy.

| Model | Acc. | F1 | Params |
|---|---|---|---|
| Base | **74.3** | 0.9 | 12 |
| Large | 76.1% | $\\mathbf{0.912}$ | 1,024 |
|  | 80.2 | 0.95 | 7 |
| Huge | n/a | 81.0 ± 0.2 | 5 |
"""


def test_grid_parsing_and_cell_eligibility():
    g = parse_grid(GRID)
    assert g["header"] == ["Model", "Acc.", "F1", "Params"]
    assert len(g["rows"]) == 4
    cells = eligible_cells(g)
    # row 0: 74.3 only; row 1: all three; row 2: no row header; row 3: nothing numeric
    assert cells == [(0, 1), (1, 1), (1, 2), (1, 3)]
    assert eligible_cells(parse_grid("| a | b |\n|---|---|\n| x | 12.5 |\n| y | 13.5 |")) == []  # < 3 rows
    assert eligible_cells(parse_grid("| a |\n|---|\n| 1.234 |\n| 2.345 |\n| 3.456 |")) == []  # < 2 columns
    assert parse_grid("<table><tr><td>1</td></tr></table>") is None
    no_head = parse_grid("| a | |\n|---|---|\n| x | 12.5 |\n| y | 13.5 |\n| z | 14.5 |")
    assert eligible_cells(no_head) == []


def test_check_query_t3_value_leak_and_lengths():
    vals = value_variants("1,024")
    assert value_leaks("results for large model with 1024 parameters", vals)
    assert value_leaks("results for large model with 1,024 parameters", vals)
    assert not value_leaks("results for the 10245 run", ["1024"])
    assert value_leaks("score of −0.912 for x", value_variants("-0.912"))
    assert value_leaks("score of 0.912 for x", value_variants("-0.912"))
    assert check_query("T3", "results for the large model on parameter count", vals) is None
    assert "value" in check_query("T3", "results for the large model on 1024 parameters", vals)
    assert "table" in check_query("T3", "results in Table 3 for the large model on parameters", vals)
    assert check_query("T1", "warmup schedule transformer") is None
    assert "words" in check_query("T1", "warmup")
    assert "words" in check_query("T2", "too short question")
    assert "LaTeX" in check_query("T7", "the equation that defines $x$ in terms of y")


def test_overlap_content_words():
    assert overlap("widgets gadgets sprockets", "widgets gadgets sprockets") == 1.0
    assert overlap("the a of in", "the a of in") == 0.0  # no words of >= 4 letters
    assert overlap("Widgets and gadgets", "widgets, sprockets") == pytest.approx(1 / 3)


# ---------------------------------------------------------------------------- generation (fake Qwen)


def _doc(i: int) -> dict:
    d = make_doc()
    d["source"]["sha256"] = f"{i:02d}" * 32
    for b in d["blocks"]:
        if b["role"] == "title":
            b["text"] = b["md"] = f"Synthetic Paper {i}"
    d["tables"].append({"id": "p001-b030", "page": 1, "bbox": [0, 0, 1, 1], "caption_id": None,
                        "md": "| Model | Acc. | F1 |\n|---|---|---|\n| Base | 74.3 | 0.812 |\n"
                              "| Large | 76.1 | 0.851 |\n| Huge | 80.2 | 0.903 |"})
    return d


@pytest.fixture()
def store(tmp_path):
    s = open_db(tmp_path / "c.sqlite")
    for i in range(4):
        index_paper(s, chunk_paper(_doc(i)))
    yield s
    s.close()


SESSION = "\n".join(
    (f"User: turn {k} " if k % 2 == 0 else f"Assistant: reply {k} ") + " ".join(f"zq{k}w{j}" for j in range(80))
    for k in range(9)) + "\nUser: can you find that in my papers?"


class Fake:
    """Recorded-style fake: the answer depends only on the prompt. Optional per-kind scripts."""

    def __init__(self, first: dict | None = None):
        self.first = dict(first or {})
        self.n = 0

    def __call__(self, body: dict) -> dict:
        self.n += 1
        prompt = body["messages"][0]["content"]
        props = body["response_format"]["json_schema"]["schema"]["properties"]
        if "answers" in props:
            out = {"answers": "Can this question be answered fully" not in prompt}
        elif "session" in props:
            out = {"session": SESSION}
        else:
            h = hashlib.sha256(prompt.encode()).hexdigest()[:6]
            kind = ("t1" if "Compress it into" in prompt else "t3" if "Row of the table" in prompt
                    else "t8" if "working session" in prompt else "other")
            if kind in self.first and "previously" not in prompt and "rejected" not in prompt:
                out = {"query": self.first[kind](prompt)}
            elif kind == "t1":
                out = {"query": f"keyword{h} search terms"}
            else:
                out = {"query": f"which approach explains the observed behaviour number {h} here"}
        return {"choices": [{"message": {"content": json.dumps(out)}}]}


SMALL = {"T2": 4, "T1": 3, "T3": 3, "T4": 2, "T5": 2, "T6": 2, "T7": 2, "T8": 3}
SMALL_SEEDS = {"T3": 1, "T2": 2, "T4": 1}  # no T4 is eligible: a seed shortfall


def _gen(store, out, transport, seed=7):
    return Generator(store, load_corpus(store), Qwen(transport), out, seed=seed, generator_id="fake-qwen",
                     targets=SMALL, t8_seeds=SMALL_SEEDS)


def test_sampling_order_is_seeded_round_robin(store):
    c = load_corpus(store)
    cands = candidates(c, "T2")
    a = [x["key"] for x in sampling_order(cands, 5, "T2")]
    assert a == [x["key"] for x in sampling_order(cands, 5, "T2")]
    assert a != [x["key"] for x in sampling_order(cands, 6, "T2")]
    first_round = sampling_order(cands, 5, "T2")[:len(cands)]
    assert len({x["paper_id"] for x in first_round}) == len(cands)  # every paper before any second pick


def test_generation_is_byte_identical_for_the_same_seed(store, tmp_path):
    for d in ("r1", "r2"):
        _gen(store, tmp_path / d, Fake()).run()
    a = (tmp_path / "r1" / "queries.jsonl").read_bytes()
    assert a == (tmp_path / "r2" / "queries.jsonl").read_bytes()
    _gen(store, tmp_path / "r3", Fake(), seed=8).run()
    assert a != (tmp_path / "r3" / "queries.jsonl").read_bytes()


def test_generated_records_validate_and_link(store, tmp_path):
    out = tmp_path / "v0"
    stats = _gen(store, out, Fake()).run()
    qs = read_queries(out / "queries.jsonl")
    assert validate_file(qs, store, out) == []
    by = {q["qid"]: q for q in qs}
    types = {t: [q for q in qs if q["type"] == t] for t in SMALL}
    assert len(types["T2"]) == 4 and len(types["T1"]) == 3 and len(types["T8"]) == 3
    for q in types["T1"]:
        assert by[q["paired_qid"]]["type"] == "T2" and by[q["paired_qid"]]["gold"] == q["gold"]
    for q in types["T3"]:
        assert q["gold"]["object_id"] and q["gold"]["values"] and set(q["gold"]["cell"]) == {"row_header", "col_header"}
        assert not value_leaks(q["query"], q["gold"]["values"])
    for q in types["T8"]:
        assert set(q["variants"]) == {"raw_tail", "distilled_qwen", "oracle"}
        assert q["variants"]["oracle"] == by[q["seed_qid"]]["query"]
        assert (out / q["session_path"]).is_file()
    for q in types["T2"]:
        assert "object_id" not in q["gold"] and "values" not in q["gold"]
    assert types["T6"][0]["gold"]["sections"] == []
    # at most 3 per paper and type
    for t, lst in types.items():
        per: dict = {}
        for q in lst:
            per[q["gold"]["paper_ids"][0]] = per.get(q["gold"]["paper_ids"][0], 0) + 1
        assert max(per.values(), default=0) <= 3
    assert stats["types"]["T2"]["qwen_calls"] > 0 and stats["qwen_calls_total"] > 0
    assert stats["types"]["T4"]["shortfall"] == 2 and stats["types"]["T8"]["seed_shortfall"]["T4"] == 1
    assert (out / "prompts" / "t2.txt").is_file()
    assert json.loads((out / "generation-stats.json").read_text())["types"]["T7"]["target"] == 2


def test_generation_resumes_without_duplicates(store, tmp_path):
    out = tmp_path / "v0"
    _gen(store, out, Fake()).run(["T2"])
    n2 = len(read_queries(out / "queries.jsonl"))
    _gen(store, out, Fake()).run()
    qs = read_queries(out / "queries.jsonl")
    assert len({q["qid"] for q in qs}) == len(qs)
    assert sum(q["type"] == "T2" for q in qs) == n2 == 4
    full = tmp_path / "full"
    _gen(store, full, Fake()).run()
    assert (full / "queries.jsonl").read_bytes() == (out / "queries.jsonl").read_bytes()


def test_t3_value_leak_is_regenerated_then_dropped(store, tmp_path):
    def leak(prompt):
        return "results for the large model on accuracy 76.1 74.3 80.2 0.812 0.851 0.903"

    gen = _gen(store, tmp_path / "a", Fake({"t3": leak}))
    gen.run(["T3"])
    qs = read_queries(tmp_path / "a" / "queries.jsonl")
    st = gen.stats["types"]["T3"]
    assert len(qs) == 3 and st["regenerated"] >= 3  # every first answer leaked, the rewrite passed
    assert all(not value_leaks(q["query"], q["gold"]["values"]) for q in qs)

    class Always(Fake):
        def __call__(self, body):
            r = super().__call__(body)
            if "Row of the table" in body["messages"][0]["content"]:
                r["choices"][0]["message"]["content"] = json.dumps({"query": leak("")})
            return r

    gen = _gen(store, tmp_path / "b", Always())
    gen.run(["T3"])
    assert not (tmp_path / "b" / "queries.jsonl").exists()
    st = gen.stats["types"]["T3"]
    assert st["dropped"].get("deterministic", 0) == st["candidates_tried"] > 0 and st["shortfall"] == 3


def test_overlap_filter_rewrites_once_then_drops(store, tmp_path):
    c = load_corpus(store)

    def copy_text(prompt):  # parrots the passage: overlap 1.0 with the source
        m = re.search(r"Passage:\n(.*?)\n\nWrite one question", prompt, re.S)
        return " ".join(m.group(1).split()[:30]) if m else "x"

    gen = _gen(store, tmp_path / "a", Fake({"other": copy_text}))
    gen.run(["T2"])
    qs = read_queries(tmp_path / "a" / "queries.jsonl")
    assert len(qs) == 4 and gen.stats["types"]["T2"]["regenerated"] >= 4
    assert all(q["overlap"] <= 0.6 for q in qs)

    class Parrot(Fake):
        def __call__(self, body):
            r = super().__call__(body)
            p = body["messages"][0]["content"]
            if "Write one question" in p:
                r["choices"][0]["message"]["content"] = json.dumps({"query": copy_text(p)})
            return r

    gen = _gen(store, tmp_path / "b", Parrot())
    gen.run(["T2"])
    st = gen.stats["types"]["T2"]
    assert st["produced"] == 0 and st["dropped"]["overlap"] == st["candidates_tried"]
    assert c  # corpus loaded


def test_title_abstract_and_answerability_drops(store, tmp_path):
    class No(Fake):
        def __call__(self, body):
            r = super().__call__(body)
            if "answers" in body["response_format"]["json_schema"]["schema"]["properties"]:
                r["choices"][0]["message"]["content"] = json.dumps({"answers": False})
            return r

    gen = _gen(store, tmp_path / "a", No())
    gen.run(["T2"])
    assert gen.stats["types"]["T2"]["dropped"]["answerable"] == gen.stats["types"]["T2"]["candidates_tried"]

    class Easy(Fake):
        def __call__(self, body):
            r = super().__call__(body)
            if "answers" in body["response_format"]["json_schema"]["schema"]["properties"]:
                r["choices"][0]["message"]["content"] = json.dumps({"answers": True})
            return r

    gen = _gen(store, tmp_path / "b", Easy())
    gen.run(["T2"])
    assert gen.stats["types"]["T2"]["dropped"]["title_abstract"] == gen.stats["types"]["T2"]["candidates_tried"]


def test_t8_session_quoting_source_is_rejected(store, tmp_path):
    from paperparse_ext.findbench.sessions import session_problem
    src = "the energy is defined as follows and here m is mass and c is the speed of light in vacuum"
    assert session_problem(SESSION, src) == (None, None)
    quoted = SESSION.replace("User: turn 2", "User: here m is mass and c is the speed of light")
    assert session_problem(quoted, src)[0] == "session_quote"
    assert session_problem("User: hi\nAssistant: hello\nUser: find it", src)[0] == "session_length"
    assert session_problem(SESSION.replace("User:", "Researcher:"), src)[0] == "session_format"


# ---------------------------------------------------------------------------- record schema


def _good() -> dict:
    return {"qid": "t3-0007", "type": "T3", "target": "result", "aspect": None, "query": "results for x on y here",
            "variants": {}, "paired_qid": None, "seed_qid": None,
            "gold": {"paper_ids": ["a" * 16], "sections": [["a" * 16, "s004"]], "chunk_ids": ["b" * 24],
                     "object_id": "p003-b007", "values": ["74.3"], "cell": {"row_header": "r", "col_header": "c"}},
            "source": {"chunk_id": "b" * 24, "kind": "table", "text_sha256": "c" * 64, "page": 6,
                       "generator": "m", "prompt": "t3.txt", "prompt_sha256": "d" * 64},
            "overlap": 0.31, "status": "auto"}


def test_record_schema_fixture():
    assert validate_record(_good()) == []
    bad = copy.deepcopy(_good())
    bad["query"] = "results for x on 74.3 here"
    assert any("contains its value" in p for p in validate_record(bad))
    bad = copy.deepcopy(_good())
    bad["gold"]["values"] = ["0.9"]
    assert any("significant" in p for p in validate_record(bad))
    bad = copy.deepcopy(_good())
    del bad["gold"]["object_id"]
    assert any("object_id" in p for p in validate_record(bad))
    bad = copy.deepcopy(_good())
    bad.update(type="T1", qid="t1-0001")
    assert validate_record(bad)
    bad = copy.deepcopy(_good())
    del bad["status"]
    assert validate_record(bad) == ["missing status"]


# ---------------------------------------------------------------------------- review sheet


def test_review_sheet_round_trip(store, tmp_path):
    out = tmp_path / "v0"
    _gen(store, out, Fake()).run()
    qs = read_queries(out / "queries.jsonl")
    n = write_sheet(qs, store, out / "review.tsv", seed=3, per_type=2)
    lines = (out / "review.tsv").read_text().splitlines()
    assert lines[0].split("\t") == list(COLUMNS) and n == len(lines) - 1
    types = [ln.split("\t")[1] for ln in lines[1:]]
    assert all(types.count(t) == min(2, sum(q["type"] == t for q in qs)) for t in set(types))
    assert all(len(ln.split("\t")) == len(COLUMNS) for ln in lines)
    t3 = [ln.split("\t") for ln in lines[1:] if ln.split("\t")[1] == "T3"]
    assert t3 and t3[0][7]  # gold_value
    assert write_sheet(qs, store, tmp_path / "again.tsv", seed=3, per_type=2) == n
    assert (tmp_path / "again.tsv").read_text() == (out / "review.tsv").read_text()
    rows = [ln.split("\t") for ln in lines[1:]]
    rows[0][8] = "accept"
    rows[1][8] = "fix"
    rows[1][9] = "a better fixed query for this record"
    rows[2][8] = "drop"
    (out / "review.tsv").write_text("\n".join(["\t".join(COLUMNS)] + ["\t".join(r) for r in rows]) + "\n")
    res = apply_review(out / "review.tsv", out / "queries.jsonl")
    assert res == {"applied": {"accepted": 1, "fixed": 1, "dropped": 1}, "problems": []}
    by = {q["qid"]: q for q in read_queries(out / "queries.jsonl")}
    assert by[rows[0][0]]["status"] == "accepted"
    assert by[rows[1][0]]["status"] == "fixed" and by[rows[1][0]]["query"] == "a better fixed query for this record"
    assert by[rows[2][0]]["status"] == "dropped"
    assert sum(q["status"] == "auto" for q in by.values()) == len(by) - 3


# ---------------------------------------------------------------------------- the produced benchmark


def test_produced_queries_file_validates():
    out = ROOT / "findbench" / "v0"
    db = fc.BENCH_CORPUS / "corpus.sqlite"
    if not (out / "queries.jsonl").is_file() or not db.is_file():
        pytest.skip("benchmark not generated on this machine")
    s = open_db(db)
    try:
        qs = read_queries(out / "queries.jsonl")
        assert validate_file(qs, s, out) == []
        man = json.loads((out / "corpus.json").read_text())
        pids = {p["paper_id"] for p in man["papers"]}
        assert all(q["gold"]["paper_ids"][0] in pids for q in qs)
        for q in qs:
            if q["type"] == "T3":
                assert all(sig_chars(v) >= 3 for v in q["gold"]["values"])
                assert not value_leaks(q["query"], q["gold"]["values"])
    finally:
        s.close()
