"""PKG-20261127-176: rich records — sections, mention context, citation contexts, table rows, text
forms — and the chunk-size knobs (``ChunkConfig``)."""

from __future__ import annotations

import pytest

from corpus_helpers import make_doc

from paperparse_ext.corpus.chunker import (BASE_KINDS, MAX_TABLE_CELLS, ChunkConfig, RichConfig, _is_numeric,
                                           caption_label, chunk_paper, est_tokens, mention_regex, split_sentences,
                                           table_row_info, table_rows)

A_SHA = "aaaaaaaaaaaaaaaa" + "0" * 48
B_ID = "bbbbbbbbbbbbbbbb"
C_ID = "cccccccccccccccc"


def _doc(blocks, *, sha=A_SHA, tables=(), figures=(), references=()):
    """A ``paperparse-chandra/1`` dict from ``(id, role, md, extra)`` tuples in reading order."""
    out, sections = [], []
    for i, (bid, role, md, extra) in enumerate(blocks):
        b = {"id": bid, "page": extra.pop("page", 0), "bbox": [0, i, 10, i + 1], "role": role, "order": i,
             "text": md, "md": md, **extra}
        out.append(b)
        if role == "heading":
            sections.append({"id": f"s{len(sections):03d}", "block_id": bid, "title": md, "level": b.get("level", 2),
                             "number": None, "page": b["page"]})
    return {"schema": "paperparse-chandra/1", "source": {"sha256": sha, "page_count": 1},
            "pipeline": {"name": "t", "version": "1"}, "blocks": out, "sections": sections,
            "tables": list(tables), "figures": list(figures), "equations": [], "footnotes": [],
            "references": list(references)}


def _kind(res, k):
    return [c for c in res["chunks"] if c["kind"] == k]


# --- sections -----------------------------------------------------------------------------------

def test_section_records():
    long = " ".join(f"Sentence number {i} explains the method in a careful way." for i in range(40))
    d = _doc([("t", "title", "Paper T", {}),
              ("h1", "heading", "2 Method", {"level": 2}),
              ("p1", "paragraph", long, {}),
              ("h2", "heading", "2.1 Details", {"level": 3}),
              ("p2", "paragraph", "Details are short.", {}),
              ("h3", "heading", "2.2 More", {"level": 3}),
              ("h4", "heading", "3 Empty", {"level": 2})])
    res = chunk_paper(d, rich=RichConfig())
    secs = _kind(res, "section")
    assert [s["section_path"] for s in secs] == [["2 Method"], ["2 Method", "2.1 Details"]]  # only with passages
    parent, child = secs
    text, subs = parent["body"].split("\nSubsections: ")
    assert subs == "2.1 Details; 2.2 More" and parent["meta"]["subsections"] == ["2.1 Details", "2.2 More"]
    assert text.endswith(".") and text in long and est_tokens(text) <= 200  # whole sentences, ≈ 200 tokens
    assert est_tokens(text + " Sentence number 99 explains the method in a careful way.") > 200
    assert child["body"] == "Details are short." and "Subsections" not in child["body"]
    assert parent["header"] == "Paper T › 2 Method" and parent["section_id"] == "s000" and parent["page_start"] == 0
    assert parent["text_embed"] == "Paper T › 2 Method\n" + parent["body"]
    assert chunk_paper(d, rich=RichConfig(section=False))["stats"].get("section") is None
    assert _kind(chunk_paper(d, rich=RichConfig(section=False)), "section") == []


# --- mention context ----------------------------------------------------------------------------

def test_caption_labels_and_mention_regex():
    assert caption_label("**Table 3:** Results", "table") == "3"
    assert caption_label("TABLE III. Energies", "table") == "III"
    assert caption_label("Table A.1: Appendix", "table") == "A1"
    assert caption_label("Fig. 2. Overview", "figure") == "2"
    assert caption_label("(a) left panel", "figure") is None
    assert caption_label("Tabulated values", "table") is None
    rx = mention_regex("table", "3")
    for s in ("as Table 3 shows", "see Tab. 3.", "TABLE 3 lists", "in Tables 2 and 3", "(Table~3)"):
        assert rx.search(s), s
    for s in ("Table 31 shows", "Table 3.1 shows", "Figure 3 shows", "Subtable 3", "Table 13"):
        assert not rx.search(s), s
    fig = mention_regex("figure", "2")
    assert fig.search("Fig. 2a shows") and fig.search("Figure 2(b)") and not fig.search("Fig. 22")
    assert mention_regex("table", "A1").search("in Table A.1 we") and mention_regex("table", "II").search("Table II.")
    assert not mention_regex("table", "I").search("Table II.")
    assert not mention_regex("figure", "I").search("in the figure I show")  # a roman label needs a capital word
    assert mention_regex("table", "3").search("Tables 1, 2, and 3")


def test_hierarchical_labels_both_directions():
    assert caption_label("Table 3.1: Results", "table") == "3.1"
    assert caption_label("Table 3-1. Results", "table") == "3-1"
    assert caption_label("Figure 4.2.1 Overview", "figure") == "4.2.1"
    assert caption_label("Table 3. Results", "table") == "3" and caption_label("Fig. 2.", "figure") == "2"
    assert caption_label("Table A.1.2: x", "table") == "A1.2"
    t3, t31 = mention_regex("table", "3"), mention_regex("table", "3.1")
    assert t3.search("as Table 3 shows") and not t3.search("as Table 3.1 shows") and not t3.search("Table 3-1")
    assert t31.search("as Table 3.1 shows") and t31.search("Table 3-1 lists") and t31.search("see Table 3.1.")
    assert not t31.search("as Table 3 shows") and not t31.search("Table 3.11") and not t31.search("Table 3.1.2")
    d = _mention_doc()
    d["blocks"][4]["md"] = "Table 3.1: Main results."
    tab, = _kind(chunk_paper(d, rich=RichConfig()), "table")
    assert "context" not in tab  # the text mentions Table 3 only: nothing is attached to Table 3.1


def _mention_doc():
    filler = " ".join(f"Row {i} of Table 3 adds words so that the budget of the context is reached." for i in range(12))
    blocks = [("t", "title", "Paper M", {}), ("h", "heading", "1 Results", {}),
              ("p1", "paragraph", "We report scores in Table 3. Table 31 is different. As shown in Fig. 2a, "
                                  "errors drop.", {}),
              ("p2", "paragraph", "Tab. 3 also lists the baselines. " + filler + " Finally Table 3 again.", {}),
              ("cap", "table_caption", "Table 3: Main results of Table 3 style.", {}),
              ("tb", "table_body", "| a | b |\n|---|---|\n| x | 1 |", {}),
              ("fcap", "figure_caption", "Figure 2: Errors.", {}), ("fg", "figure", "", {})]
    return _doc(blocks, tables=[{"id": "tb", "page": 0, "bbox": None, "caption_id": "cap",
                                 "md": "| a | b |\n|---|---|\n| x | 1 |", "html": ""}],
                figures=[{"id": "fg", "page": 0, "bbox": None, "caption_id": "fcap", "image": None, "alt": "",
                          "subcaptions": []}])


def test_mention_context_on_tables_and_figures():
    res = chunk_paper(_mention_doc(), rich=RichConfig())
    tab, = _kind(res, "table")
    fig, = _kind(res, "figure")
    ctx = tab["context"]
    assert ctx.startswith("We report scores in Table 3. Tab. 3 also lists the baselines.")
    assert "Table 31" not in ctx and "Main results" not in ctx  # not the other label, not the caption
    assert len(ctx) <= 600 and ctx.endswith(".") and "Finally Table 3 again." not in ctx  # cut at a sentence end
    nxt = "Row 7 of Table 3 adds words so that the budget of the context is reached."
    assert ctx.endswith("Row 6 of Table 3 adds words so that the budget of the context is reached.")
    assert len(ctx + " " + nxt) > 600
    assert fig["context"] == "As shown in Fig. 2a, errors drop."
    plain = chunk_paper(_mention_doc())
    assert tab["body"] == _kind(plain, "table")[0]["body"] and tab["text_sha256"] == _kind(plain, "table")[0]["text_sha256"]
    assert tab["text_forms"]["hdr_ctx"] == tab["text_embed"] + "\nMentioned: " + ctx
    assert tab["text_forms"]["nohdr"] == tab["text_embed"].split("\n", 1)[1]  # embedded text without the header
    short = chunk_paper(_mention_doc(), rich=RichConfig(context_chars=60))
    assert _kind(short, "table")[0]["context"] == "We report scores in Table 3."
    assert "context" not in _kind(chunk_paper(_mention_doc(), rich=RichConfig(mention_context=False)), "table")[0]


def test_no_label_no_context():
    d = _mention_doc()
    d["blocks"][4]["md"] = "Main results."
    assert "context" not in _kind(chunk_paper(d, rich=RichConfig()), "table")[0]


# --- citation contexts --------------------------------------------------------------------------

def _citing_pair():
    p1 = "Intro sentence. Prior work [1] built widgets. They were slow [1]. Later sentence. Unrelated text."
    p2 = "Here [2] is a stub. And [3] is unparsed. A self cite [4] here."
    p3 = "Another section mentions [1] again. Done."
    d = _doc([("t", "title", "Paper A", {}), ("h1", "heading", "1 Intro", {}), ("b1", "paragraph", p1, {}),
              ("b2", "paragraph", p2, {}), ("h2", "heading", "2 Later", {}), ("b3", "paragraph", p3, {})])
    entries = [{"ordinal": 0, "ref_id": "r1", "status": "in_corpus", "paper_id": B_ID},
               {"ordinal": 1, "ref_id": "r2", "status": "stub", "paper_id": None},
               {"ordinal": 2, "ref_id": "r3", "status": "unparsed", "paper_id": None},
               {"ordinal": 3, "ref_id": "r4", "status": "in_corpus", "paper_id": A_SHA[:16]}]

    def m(bid, si, o):
        return {"block_id": bid, "section_id": None, "char_start": 0, "char_end": 1, "ref_id": f"r{o + 1}",
                "ordinal": o, "sentence_index": si}

    refs = {"paper_id": A_SHA[:16], "entries": entries,
            "mentions": [m("b1", 1, 0), m("b1", 2, 0), m("b2", 0, 1), m("b2", 1, 2), m("b2", 2, 3), m("b3", 0, 0)]}
    return d, refs


def test_cite_context_records_under_the_cited_paper():
    d, refs = _citing_pair()
    res = chunk_paper(d, refs=refs, rich=RichConfig(), cited_titles={B_ID: "Paper B"})
    cites = res["cite_contexts"]
    assert all(c["kind"] == "cite_context" for c in cites) and not _kind(res, "cite_context")
    assert len(cites) == 2  # twice in one paragraph (merged) + once elsewhere; stub, unparsed, self: none
    one, two = cites
    assert {c["paper_id"] for c in cites} == {B_ID}
    assert one["body"] == "Intro sentence. Prior work [1] built widgets. They were slow [1]. Later sentence."
    assert one["meta"] == {"citing_paper_id": A_SHA[:16], "citing_section_path": ["1 Intro"], "citing_block_id": "b1",
                           "ref_id": "r1", "sentences": [0, 3], "n_mentions": 2}
    assert two["body"] == "Another section mentions [1] again. Done." and two["meta"]["citing_section_path"] == ["2 Later"]
    assert one["header"] == "Paper B" and one["text_embed"] == "Paper B\n" + one["body"]
    assert one["text_forms"] == {"nohdr": one["body"]}
    from paperparse_ext.corpus.chunker import _sha
    assert one["chunk_id"] == _sha(f"{B_ID}|cite_context|{A_SHA[:16]}|b1|1")[:24]
    assert res["stats"]["cite_context"] == 2
    again = chunk_paper(d, refs=refs, rich=RichConfig())
    assert [c["chunk_id"] for c in again["cite_contexts"]] == [c["chunk_id"] for c in cites]  # header-independent ids
    assert again["cite_contexts"][0]["header"] == ""
    assert chunk_paper(d, rich=RichConfig())["cite_contexts"] == []  # no refs line: none
    assert "cite_contexts" not in chunk_paper(d, refs=refs, rich=RichConfig(cite_context=False))
    bad = dict(refs, paper_id=C_ID)
    with pytest.raises(ValueError):
        chunk_paper(d, refs=bad, rich=RichConfig())


def test_far_mentions_in_one_block_stay_apart():
    sents = " ".join(f"S{i} [1] text." if i in (0, 6) else f"S{i} plain." for i in range(8))
    d = _doc([("t", "title", "A", {}), ("b", "paragraph", sents, {})])
    refs = {"paper_id": A_SHA[:16], "entries": [{"ordinal": 0, "ref_id": "r1", "status": "in_corpus", "paper_id": B_ID}],
            "mentions": [{"block_id": "b", "ordinal": 0, "sentence_index": i} for i in (0, 6)]}
    cites = chunk_paper(d, refs=refs, rich=RichConfig())["cite_contexts"]
    assert [c["meta"]["sentences"] for c in cites] == [[0, 1], [5, 7]]


# --- table rows ---------------------------------------------------------------------------------

SPAN_HTML = """<table><thead>
<tr><th rowspan="2">Data</th><th rowspan="2">Model</th><th colspan="2">BLEU</th></tr>
<tr><th>En-De</th><th>En-Fr</th></tr></thead><tbody>
<tr><td rowspan="2">WMT</td><td>Base</td><td>27.3</td><td>38.1</td></tr>
<tr><td>Big</td><td><b>28.4</b></td><td>41.0</td></tr>
<tr><td>IWSLT</td><td>Base</td><td>n/a</td><td>—</td></tr>
</tbody></table>"""


def test_table_rows_with_two_row_header_and_spanning_first_column():
    rows = table_rows({"html": SPAN_HTML, "md": ""}, "Table 2: Translation quality.", 200)
    assert rows == [(2, "Table 2: Translation quality. | WMT | Model = Base; BLEU / En-De = 27.3; BLEU / En-Fr = 38.1"),
                    (3, "Table 2: Translation quality. | WMT | Model = Big; BLEU / En-De = **28.4**; BLEU / En-Fr = 41.0"),
                    (4, "Table 2: Translation quality. | IWSLT | Model = Base; BLEU / En-De = n/a; BLEU / En-Fr = —")]
    assert table_row_info({"html": SPAN_HTML}, "", 200)["header"] == "thead"  # a structural header: any value is data
    assert [r for r, _ in table_rows({"html": SPAN_HTML, "md": ""}, "c", 1)] == [2]
    assert table_rows({"html": "", "md": SPAN_HTML}, "Table 2: Translation quality.", 200) == rows  # HTML kept in md


def test_table_rows_pipe_text_only_cap_and_records():
    md = "| name | value |\n|---|---|\n" + "\n".join(f"| row{i} | {i}.5 |" for i in range(10))
    rows = table_rows({"md": md, "html": ""}, "", 200)
    assert len(rows) == 10 and rows[0] == (1, "row0 | value = 0.5")
    assert len(table_rows({"md": md, "html": ""}, "", 3)) == 3
    text_only = "| a | b |\n|---|---|\n| x | y |\n| z | w |"
    assert table_rows({"md": text_only, "html": ""}, "cap", 200) == [(1, "cap | x | b = y"), (2, "cap | z | b = w")]
    no_header = "| x | y |\n| z | w |"  # no structure and no numeric cell: nothing to infer a header from
    assert table_rows({"md": no_header, "html": ""}, "cap", 200) == []
    d = make_doc()
    res = chunk_paper(d, rich=RichConfig(row_max_per_table=5))
    trs = _kind(res, "table_row")
    assert len(trs) == 5 and trs[0]["body"] == "Table 1: CAPTIONWORD results. | row0 | value = 0"  # header: name | value
    tid = _kind(res, "table")[0]["object_id"]
    from paperparse_ext.corpus.chunker import _sha
    assert trs[0]["meta"] == {"row": 1, "table_object_id": tid} and trs[0]["object_id"] == tid
    assert trs[0]["chunk_id"] == _sha(f"{res['paper']['paper_id']}|table_row|{tid}|1")[:24]
    assert len(_kind(chunk_paper(d, rich=RichConfig()), "table_row")) == 40


SIMCLR_HTML = """<table><thead><tr><th rowspan="2">Methods</th><th colspan="3">Strength</th></tr>
<tr><th>1/8</th><th>1/4</th><th>1</th></tr></thead>
<tbody><tr><td>SimCLR</td><td>59.6</td><td>61.0</td><td>63.2</td></tr></tbody></table>"""
GROUP_HTML = """<table><thead><tr><th colspan="3">Benchmark results</th></tr><tr><th>Bench</th><th>A</th><th>B</th></tr>
</thead><tbody><tr><td colspan="3"><i>Group one</i></td></tr><tr><td>r1</td><td>1.0</td><td>2.0</td></tr>
<tr><td colspan="3"><i>Group two</i></td></tr><tr><td>r2</td><td>3.0</td><td>4.0</td></tr></tbody></table>"""
UNIT_HTML = """<table><tr><th></th><th>X</th></tr><tr><td>energy</td><td>0.19 kWh</td></tr><tr><td>time</td><td>3 h</td></tr>
<tr><td>share</td><td>0.4 %</td></tr></table>"""


def test_numeric_header_row_comes_from_thead():  # SimCLR: "1/8 1/4 1" is a header row, not data
    info = table_row_info({"html": SIMCLR_HTML}, "Table 1: x", 200)
    assert info["header"] == "thead"
    assert info["rows"] == [(2, "Table 1: x | SimCLR | Strength / 1/8 = 59.6; Strength / 1/4 = 61.0; Strength / 1 = 63.2")]


def test_group_dividers_prefix_rows_and_never_label_columns():
    rows = table_rows({"html": GROUP_HTML}, "", 200)
    assert rows == [(3, "*Group one* › r1 | A = 1.0; B = 2.0"), (5, "*Group two* › r2 | A = 3.0; B = 4.0")]
    assert all("Benchmark results" not in t for _, t in rows)  # a full-width header row is a title


def test_unit_cells_and_leading_th_rows():
    info = table_row_info({"html": UNIT_HTML}, "", 200)
    assert info["header"] == "th" and [t for _, t in info["rows"]] == ["energy | X = 0.19 kWh", "time | X = 3 h",
                                                                       "share | X = 0.4 %"]
    for x in ("0.19 kWh", "3 h", "0.4 %", "1e-4", "$10^{-3}$", "<0.01", "~3", "1.2M", "85.2 ± 0.3", "**85.2**"):
        assert _is_numeric(x), x
    for x in ("-", "N/A", "ResNet-50", "BERT", "v2", "✓"):
        assert not _is_numeric(x), x
    inferred = "| a | b |\n| energy | 0.19 kWh |"  # no structure: the unit cell is numeric, row 0 is the header
    assert table_row_info({"md": inferred}, "", 200)["rows"] == [(1, "energy | b = 0.19 kWh")]


def test_ambiguous_structure_gives_no_rows():
    repeated = """<table><thead><tr><th>m</th><th>e</th></tr></thead><tbody><tr><td>x</td><td>1</td></tr>
    <tr><th>n</th><th>layers</th></tr><tr><td>y</td><td>2</td></tr></tbody></table>"""
    spans_down = """<table><thead><tr><th rowspan="3">m</th><th>e</th></tr></thead><tbody><tr><td>1</td></tr>
    <tr><td>2</td></tr></tbody></table>"""
    late_thead = """<table><tbody><tr><td>x</td><td>1</td></tr></tbody><thead><tr><th>m</th><th>e</th></tr></thead></table>"""
    nested = """<table><tr><th>m</th><th>e</th></tr><tr><td><table><tr><td>1</td></tr></table></td><td>2</td></tr></table>"""
    unlabelled = """<table><thead><tr><th>m</th><th></th></tr></thead><tbody><tr><td>x</td><td>1</td></tr></tbody></table>"""
    for html in (repeated, spans_down, late_thead, nested, unlabelled):
        info = table_row_info({"html": html}, "", 200)
        assert info["ambiguous"] and info["rows"] == [], html
    d = make_doc()
    d["tables"][0]["html"] = repeated
    res = chunk_paper(d, rich=RichConfig())
    assert res["stats"]["table_header"]["ambiguous"] == 1 and _kind(res, "table_row") == []


def test_expanded_cells_are_bounded():
    big = '<table><tr><td rowspan="3000" colspan="3000">1</td></tr></table>'
    with pytest.raises(ValueError, match=str(MAX_TABLE_CELLS)):
        table_rows({"html": big}, "", 1)
    d = make_doc()
    d["tables"][0]["html"] = big
    with pytest.raises(ValueError):  # the chunk stage records it as a per-paper error
        chunk_paper(d, rich=RichConfig())
    assert chunk_paper(d)["chunks"]  # without table rows the paper chunks as before


# --- configuration knobs --------------------------------------------------------------------------

def test_rich_config_from_index_json():
    assert RichConfig.from_config(None) == RichConfig.off() == RichConfig.from_config(False)
    assert RichConfig.from_config(True) == RichConfig()
    assert RichConfig.from_config({"table_row": False}).as_dict()["table_row"] is False
    assert RichConfig.from_config({}).kinds() == ("section", "cite_context", "table_row")
    for bad in ({"tablerow": True}, {"section": 1}, {"row_max_per_table": 0}, {"context_chars": 10**6}, "yes"):
        with pytest.raises(ValueError):
            RichConfig.from_config(bad)
    for bad in ({"max_tokens": 10}, {"overlap": 0.9}, {"max_tokens": 400, "split_tokens": 100}, {"size": 1}):
        with pytest.raises(ValueError):
            ChunkConfig.from_dict(bad)


def test_overlap_repeats_trailing_sentences_and_size_changes_packing():
    d = make_doc()
    base = [c for c in chunk_paper(d)["chunks"] if c["kind"] == "passage"]
    ov = [c for c in chunk_paper(d, chunking=ChunkConfig(overlap=0.15))["chunks"] if c["kind"] == "passage"]
    assert len(ov) == len(base)
    repeated = [(a, b, prev) for a, b, prev in zip(ov[1:], base[1:], base) if a["body"] != b["body"]]
    assert repeated  # long sections: the next passage starts with the previous one's last sentences
    for a, b, prev in repeated:
        tail, rest = a["body"].split("\n\n", 1)
        assert rest == b["body"] and est_tokens(tail) <= 60 and a["meta"]["overlap_chars"] == len(tail)
        assert " ".join(prev["body"].split()).endswith(tail) and tail.endswith(".")
        assert a["section_id"] == prev["section_id"]
    assert ov[0] == base[0]
    small = [c for c in chunk_paper(d, chunking=ChunkConfig(max_tokens=200))["chunks"] if c["kind"] == "passage"]
    assert len(small) > len(base) and all(c["n_tokens_est"] <= 200 + 40 for c in small if "LONGWORD" in c["body"])


def test_text_forms_on_every_record():
    res = chunk_paper(make_doc(), rich=RichConfig())
    for c in res["chunks"]:
        assert c["text_forms"]["nohdr"] == c["text_embed"][len(c["header"]) + 1:], c["kind"]
    assert all("text_forms" not in c for c in chunk_paper(make_doc(), rich=RichConfig(text_forms=False))["chunks"])
    assert {c["kind"] for c in res["chunks"]} >= set(BASE_KINDS) | {"section", "table_row"}
    assert split_sentences("A. B.") == ["A.", "B."]  # the shared sentence rule (REFS_FORMAT) is untouched


RESNET_HTML = """<table><thead><tr><th>layer name</th><th>18-layer</th><th>34-layer</th><th>50-layer</th></tr></thead>
<tbody><tr><td>conv1</td><td colspan="3">7×7, 64, stride 2</td></tr>
<tr><td>conv2_x</td><td>[3×3, 64]×2</td><td>[3×3, 64]×3</td><td>[1×1, 64]×3</td></tr></tbody></table>"""
TRANSFORMER_HTML = """<table><thead><tr><th></th><th>N</th><th>d_model</th><th>d_ff</th><th>PPL</th><th>BLEU</th></tr></thead>
<tbody><tr><td>base</td><td>6</td><td>512</td><td>2048</td><td>4.92</td><td>25.8</td></tr>
<tr><td>(E)</td><td colspan="3">positional embedding instead of sinusoids</td><td>4.92</td><td>25.7</td></tr></tbody></table>"""
MIXED_GROUPS_HTML = """<table><thead><tr><th>Method</th><th>Acc</th></tr></thead><tbody>
<tr><td colspan="2">Supervised</td></tr><tr><td>a</td><td>1.0</td></tr>
<tr><td>Self-supervised</td><td></td></tr><tr><td>b</td><td>2.0</td></tr>
<tr><td colspan="2">Semi-supervised</td></tr><tr><td>c</td><td>3.0</td></tr></tbody></table>"""


def test_spanning_value_cells_carry_every_spanned_label():
    rows = table_rows({"html": RESNET_HTML}, "", 200)
    assert rows[0] == (1, "conv1 | 18-layer / 34-layer / 50-layer = 7×7, 64, stride 2")
    assert rows[1][1] == "conv2_x | 18-layer = [3×3, 64]×2; 34-layer = [3×3, 64]×3; 50-layer = [1×1, 64]×3"
    rows = table_rows({"html": TRANSFORMER_HTML}, "", 200)
    assert rows[1] == (2, "(E) | N / d_model / d_ff = positional embedding instead of sinusoids; PPL = 4.92; BLEU = 25.7")


def test_both_group_row_shapes_in_one_table():
    assert [t for _, t in table_rows({"html": MIXED_GROUPS_HTML}, "", 200)] == [
        "Supervised › a | Acc = 1.0", "Self-supervised › b | Acc = 2.0", "Semi-supervised › c | Acc = 3.0"]
    pipe = "| Method | Acc |\n|---|---|\n| Group A | |\n| a | 1.0 |\n| Group B | |\n| b | 2.0 |"
    assert [t for _, t in table_rows({"md": pipe}, "", 200)] == ["Group A › a | Acc = 1.0", "Group B › b | Acc = 2.0"]
