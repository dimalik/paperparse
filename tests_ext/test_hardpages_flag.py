"""PKG-20261120-R3: flag() on the synthetic factory document."""

from __future__ import annotations

import importlib
import inspect

import pytest
from ext_factories import make_document

from paperparse.model import Diagnostic, XRef
from paperparse_ext.hardpages import FlagItem, HardPageConfig, flag

flag_mod = importlib.import_module("paperparse_ext.hardpages.flag")


def _doc(hard: bool = True):
    return make_document(None, hard=hard)


def _by_id(items: list[FlagItem]) -> dict[str, FlagItem]:
    return {it.item_id: it for it in items}


def _codes(reasons) -> list[str]:
    return [r.code for r in reasons]


def _eq(doc, eid):
    return next(e for e in doc.equations if e.id == eid)


def test_easy_document_has_no_items():
    assert flag(_doc(hard=False)) == []


def test_hard_document_items_and_difficulty():
    items = flag(_doc())
    assert [it.item_id for it in items] == ["eq-002", "tbl-01", "page-002"]
    by = _by_id(items)
    assert _codes(by["eq-002"].difficulty) == [
        "eq_unvalidated", "eq_low_score", "eq_diag:equation_unvalidated"]
    assert by["eq-002"].difficulty[1].value == pytest.approx(0.31)
    assert _codes(by["tbl-01"].difficulty) == ["tbl_inconsistent", "tbl_ungrounded"]
    assert by["tbl-01"].difficulty[1].value == pytest.approx(1 / 9)
    assert _codes(by["page-002"].difficulty) == ["page_diag:page_layout_fallback"]


def test_hard_document_item_shape():
    by = _by_id(flag(_doc()))
    eq = by["eq-002"]
    assert (eq.kind, eq.page, eq.target_id) == ("equation", 1, "eq-002")
    assert eq.bbox == (72.0, 272.0, 540.0, 312.0)
    pg = by["page-002"]
    assert (pg.kind, pg.page, pg.target_id, pg.bbox) == ("page", 2, None, None)
    assert by["tbl-01"].kind == "table"


def test_hard_document_priorities():
    by = _by_id(flag(_doc()))
    tbl = by["tbl-01"]
    assert tbl.priority == "high"
    assert _codes(tbl.importance) == ["xref_count", "insight_evidence", "result_evidence"]
    assert tbl.importance[0].value == 1
    assert by["eq-002"].priority == "normal"
    assert by["eq-002"].importance == []
    assert by["page-002"].priority == "normal"


def test_appendix_equation_is_low():
    doc = _doc(hard=False).model_copy(deep=True)
    _eq(doc, "eq-003").validated = False
    items = flag(doc)
    assert [it.item_id for it in items] == ["eq-003"]
    assert _codes(items[0].importance) == ["in_appendix"]
    assert items[0].priority == "low"


def test_numbered_referenced_equation_is_normal():
    doc = _doc(hard=False).model_copy(deep=True)
    _eq(doc, "eq-001").validated = False
    (it,) = flag(doc)
    assert it.item_id == "eq-001"
    assert _codes(it.importance) == ["xref_count", "numbered"]
    assert it.importance[0].value == 1
    assert it.priority == "normal"


def test_twice_referenced_equation_is_high():
    doc = _doc(hard=False).model_copy(deep=True)
    _eq(doc, "eq-001").validated = False
    text = doc.block("p001-b001").text
    doc.xrefs.append(XRef(block_id="p001-b001", start=0, end=len(text), text=text,
                          target_kind="equation", target_id="eq-001"))
    (it,) = flag(doc)
    assert it.importance[0].code == "xref_count" and it.importance[0].value == 2
    assert it.priority == "high"


def test_missing_latex_only_reason():
    doc = _doc(hard=False).model_copy(deep=True)
    e = _eq(doc, "eq-001")
    e.latex = None
    (it,) = flag(doc)
    assert it.item_id == "eq-001"
    assert _codes(it.difficulty) == ["eq_no_latex"]


def test_requeried_table():
    doc = _doc(hard=False).model_copy(deep=True)
    doc.tables[0].flags = ["requeried"]
    (it,) = flag(doc)
    assert it.item_id == "tbl-01"
    assert _codes(it.difficulty) == ["tbl_requeried"]


def test_empty_table():
    doc = _doc(hard=False).model_copy(deep=True)
    doc.tables[0].cells = []
    (it,) = flag(doc)
    assert _codes(it.difficulty) == ["tbl_empty"]


def test_suspect_text_layer_page():
    doc = _doc(hard=False).model_copy(deep=True)
    doc.pages[0].text_layer = "suspect"
    (it,) = flag(doc)
    assert it.item_id == "page-000"
    assert _codes(it.difficulty) == ["page_text_layer"]
    assert it.difficulty[0].detail == "suspect"
    # page 0 holds the abstract block cited by the tldr evidence
    assert _codes(it.importance) == ["insight_evidence"]
    assert it.priority == "high"


def test_equation_density():
    items = flag(_doc(hard=False), HardPageConfig(eq_dense_count=2))
    (it,) = items
    assert it.item_id == "page-001"
    assert _codes(it.difficulty) == ["page_eq_density"]
    assert it.difficulty[0].value == 2


def test_table_cell_density():
    (it,) = flag(_doc(hard=False), HardPageConfig(tbl_dense_cells=9))
    assert it.item_id == "page-001"
    assert _codes(it.difficulty) == ["page_table_cells"]
    assert it.difficulty[0].value == 9
    # page 1 holds tbl-01, which backs a result
    assert _codes(it.importance) == ["insight_evidence", "result_evidence"]


def test_no_insights():
    doc = _doc().model_copy(deep=True)
    doc.insights = None
    by = _by_id(flag(doc))
    for it in by.values():
        assert not {"insight_evidence", "result_evidence"} & set(_codes(it.importance))
    assert _codes(by["tbl-01"].importance) == ["xref_count"]
    assert by["tbl-01"].priority == "normal"


@pytest.mark.parametrize("code", ["tables_truncation_retry", "table_inconsistent"])
def test_ignored_diagnostics_create_no_page_item(code):
    doc = _doc(hard=False).model_copy(deep=True)
    doc.diagnostics = [Diagnostic(severity="warn", code=code, stage="tables",
                                  message="synthetic", page=1, block_id=None)]
    assert flag(doc) == []


def test_unmatched_equation_diagnostic_ignored():
    doc = _doc(hard=False).model_copy(deep=True)
    doc.diagnostics = [Diagnostic(severity="warn", code="equation_latex_failed",
                                  stage="equations", message="x", page=1,
                                  block_id="p001-b003")]
    assert flag(doc) == []


def test_zero_area_bbox_becomes_none():
    doc = _doc(hard=False).model_copy(deep=True)
    e = _eq(doc, "eq-001")
    e.validated = False
    e.bbox = (100.0, 100.0, 100.0, 200.0)
    (it,) = flag(doc)
    assert it.bbox is None


def test_flag_does_not_mutate():
    doc = _doc()
    before = doc.model_dump_json()
    flag(doc)
    assert doc.model_dump_json() == before


def test_config_load_and_hash(tmp_path):
    assert HardPageConfig.load(None) == HardPageConfig()
    p = tmp_path / "c.yaml"
    p.write_text("eq_dense_count: 3\n", encoding="utf-8")
    cfg = HardPageConfig.load(p)
    assert cfg.eq_dense_count == 3
    h = HardPageConfig().config_hash()
    assert len(h) == 12 and h == HardPageConfig().config_hash()
    assert cfg.config_hash() != h
    p.write_text("bogus: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        HardPageConfig.load(p)


def test_no_keyword_matching_in_flag_source():
    assert inspect.ismodule(flag_mod)
    src = inspect.getsource(flag_mod)
    assert "def flag(" in src and len(src) > len(inspect.getsource(flag))
    for needle in ("caption_text", ".text.lower", "re.search", "re.match", ".glyphs",
                   "statement"):
        assert needle not in src
