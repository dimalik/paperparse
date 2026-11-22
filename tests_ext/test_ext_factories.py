import hashlib
import re

import pymupdf
import pytest
from ext_factories import BLOCK_SPECS, PAGE_H, PAGE_W, make_document, make_pdf

import paperparse_ext
from paperparse.model import FLOW_ROLES, Document


def _ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


@pytest.fixture(params=[True, False], ids=["hard", "easy"])
def any_doc(request):
    return make_document(hard=request.param)


def test_version():
    assert paperparse_ext.__version__ == "0.1.0"


def test_roundtrip(any_doc):
    assert Document.model_validate_json(any_doc.to_json()) == any_doc


def test_determinism(tmp_path):
    assert make_document() == make_document()
    assert make_document(hard=False) == make_document(hard=False)
    a, b = make_pdf(tmp_path / "a.pdf"), make_pdf(tmp_path / "b" / "b.pdf")
    texts = []
    for p in (a, b):
        with pymupdf.open(p) as d:
            texts.append((d.page_count, [pg.get_text() for pg in d]))
    assert texts[0] == texts[1]


def test_ids_resolve(any_doc):
    d = any_doc
    ids = {b.id for b in d.blocks}
    sec_ids = {s.id for s in d.sections}
    for s in d.sections:
        assert set(s.block_ids) <= ids
        assert s.heading_block_id is None or s.heading_block_id in ids
        assert set(s.heading_block_ids) <= ids
    for t in d.tables:
        assert set(t.caption_block_ids) <= ids and set(t.body_block_ids) <= ids
    for f in d.figures:
        assert set(f.caption_block_ids) <= ids
    for e in d.equations:
        assert e.block_id in ids
    ref_ids = {r.id for r in d.references}
    for r in d.references:
        assert set(r.block_ids) <= ids
    for c in d.citations:
        assert c.block_id in ids and set(c.ref_ids) <= ref_ids
    targets = {"table": {t.id for t in d.tables}, "equation": {e.id for e in d.equations},
               "figure": {f.id for f in d.figures}}
    for x in d.xrefs:
        assert x.block_id in ids and x.target_id in targets[x.target_kind]
    m = d.metadata
    assert set(m.title_block_ids) <= ids and set(m.abstract_block_ids) <= ids
    for a in m.authors:
        assert all(v[0] in ids for v in a.spans.values())
    tbl_ids = {t.id for t in d.tables}
    for cl in [d.insights.tldr, *d.insights.results]:
        for ev in cl.evidence:
            assert ev.block_id is None or ev.block_id in ids
            assert ev.table_id is None or ev.table_id in tbl_ids
    for dg in d.diagnostics:
        assert dg.block_id is None or dg.block_id in ids
    for b in d.blocks:
        assert b.section_id is None or b.section_id in sec_ids


def test_spans_equal_slices(any_doc):
    d = any_doc
    for c in d.citations:
        assert d.block(c.block_id).text[c.start:c.end] == c.text
    for x in d.xrefs:
        assert d.block(x.block_id).text[x.start:x.end] == x.text
    for r in d.references:
        values = {"authors": r.fields.authors, "title": [r.fields.title],
                  "venue": [r.fields.venue], "year": [r.fields.year]}
        assert set(r.field_spans) == set(values)
        for k, spans in r.field_spans.items():
            assert len(spans) == len(values[k])
            for (s, e), v in zip(spans, values[k]):
                assert r.raw[s:e] == v
    for a in d.metadata.authors:
        bid, s, e = a.spans["name"]
        assert d.block(bid).text[s:e] == a.name
    for ev in d.insights.tldr.evidence:
        if ev.grounded:
            assert d.block(ev.block_id).text[ev.start:ev.end] == ev.quote


def test_flow_order(any_doc):
    expected = 0
    for b in any_doc.blocks:
        if b.role in FLOW_ROLES:
            assert b.order == expected
            expected += 1
        else:
            assert b.order is None
    assert [b.order for b in any_doc.flow_blocks()] == list(range(expected))
    assert [(b.page, b.id) for b in any_doc.blocks] == sorted((b.page, b.id) for b in any_doc.blocks)
    assert len(any_doc.blocks) == len(BLOCK_SPECS)


def test_hard_variant():
    d = make_document(hard=True)
    eq = {e.id: e for e in d.equations}
    assert eq["eq-002"].validated is False
    t = d.tables[0]
    assert t.flags == ["inconsistent", "ungrounded_cells:1"]
    assert [c.grounded for c in t.cells].count(False) == 1
    assert len(d.diagnostics) == 4


def test_easy_variant():
    d = make_document(hard=False)
    assert d.diagnostics == []
    assert d.tables[0].flags == []
    assert all(e.validated for e in d.equations)
    assert all(c.grounded for c in d.tables[0].cells)


def test_pdf_content(synth_pdf):
    with pymupdf.open(synth_pdf) as pdf:
        assert pdf.page_count == 3
        for p in pdf:
            assert (p.rect.width, p.rect.height) == (PAGE_W, PAGE_H)
        page_text = [_ws(p.get_text()) for p in pdf]
    for page, _idx, _role, text, _sec in BLOCK_SPECS:
        assert _ws(text) in page_text[page]


def test_source_sha(synth_pdf, synth_doc):
    assert synth_doc.source.sha256 == hashlib.sha256(synth_pdf.read_bytes()).hexdigest()
    assert synth_doc.source.path == str(synth_pdf)
    assert make_document().source.sha256 == "0" * 64
