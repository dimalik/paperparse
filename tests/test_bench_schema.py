"""Tests for benchmark schemas (PKG-02, DESIGN §16.3-16.5)."""

from __future__ import annotations

import hashlib
import json

import pytest
from pydantic import ValidationError

from paperparse.bench.schema import (
    PARAM_KINDS, TEST_PARAMS, BenchTest, GoldAuthor, GoldCell, GoldCitation, GoldDoc,
    GoldElement, GoldEquation, GoldFigure, GoldFootnote, GoldReference, GoldTable,
    Overrides, apply_overrides, canonical_json, dump_tests, load_tests,
)

REQUIRED_SAMPLE = {
    "text_present": {"text": "hello world"},
    "text_absent": {"text": "arXiv:1706.03762v7"},
    "region_not_flow": {"page": 0, "bbox": [0, 0, 10, 10]},
    "order": {"before": "a", "after": "b"},
    "heading": {"title": "Introduction"},
    "in_section": {"text": "x", "section_title": "Intro"},
    "table_shape": {"label": "Table 1", "n_rows": 3, "n_cols": 4},
    "table_cell": {"label": "Table 1", "cell": "28.4"},
    "footnote": {"marker": "1", "text_start": "Code at"},
    "ref_count": {"n": 40},
    "reference": {"title": "Attention is all you need"},
    "citation": {"context_before": "as shown by", "ref_titles": ["A title"]},
    "equation": {"number": "1"},
    "figure": {"label": "Figure 1", "caption_start": "The Transformer"},
    "url": {"url": "https://github.com/x/y"},
    "metadata_title": {"title": "Attention"},
    "metadata_authors": {"names": ["A", "B"]},
    "metadata_email": {"email": "a@x.org"},
}

KW = {"paper_id": "attention", "pdf_id": "arxiv"}


def test_table_covers_18_types():
    assert set(TEST_PARAMS) == set(REQUIRED_SAMPLE) and len(TEST_PARAMS) == 18


@pytest.mark.parametrize("ttype", sorted(REQUIRED_SAMPLE))
def test_make_required_missing_extra(ttype):
    params = REQUIRED_SAMPLE[ttype]
    t = BenchTest.make(ttype, params, **KW)
    assert t.type == ttype and t.params == params and len(t.id) == 12
    for key in params:
        partial = {k: v for k, v in params.items() if k != key}
        with pytest.raises(ValidationError):
            BenchTest.make(ttype, partial, **KW)
    with pytest.raises(ValidationError):
        BenchTest.make(ttype, {**params, "zz_unknown": 1}, **KW)


@pytest.mark.parametrize("ttype", sorted(REQUIRED_SAMPLE))
def test_optional_params_accepted_absent_or_none(ttype):
    _, optional = TEST_PARAMS[ttype]
    params = REQUIRED_SAMPLE[ttype]
    BenchTest.make(ttype, {**params, **{k: None for k in optional}}, **KW)
    sample = {"str": "v", "str0": "", "int0": 0, "int1": 1, "strlist": ["v"],
              "bbox": [0, 0, 1, 1]}
    BenchTest.make(ttype, {**params, **{k: sample[PARAM_KINDS[k]] for k in optional}}, **KW)


def test_required_params_not_nullable():
    with pytest.raises(ValidationError):
        BenchTest.make("text_present", {"text": None}, **KW)


@pytest.mark.parametrize("ttype,params,page", [
    ("text_present", {"text": None}, None),
    ("text_present", {"text": "  "}, None),
    ("text_present", {"text": 3}, None),
    ("ref_count", {"n": -1}, None),
    ("ref_count", {"n": True}, None),
    ("ref_count", {"n": 1.0}, None),
    ("table_shape", {"label": "Table 1", "n_rows": 0, "n_cols": 2}, None),
    ("table_shape", {"label": "Table 1", "n_rows": 2, "n_cols": 0}, None),
    ("heading", {"title": "Intro", "level": -1}, None),
    ("reference", {"title": "T", "index": -2}, None),
    ("heading", {"title": "Intro", "number": " "}, None),
    ("citation", {"context_before": "as in", "ref_titles": []}, None),
    ("citation", {"context_before": "as in", "ref_titles": ["ok", " "]}, None),
    ("citation", {"context_before": "as in", "ref_titles": "a title"}, None),
    ("metadata_authors", {"names": []}, None),
    ("region_not_flow", {"page": 0, "bbox": [0, float("nan"), 10, 10]}, None),
    ("region_not_flow", {"page": 0, "bbox": [0, 0, float("inf"), 10]}, None),
    ("region_not_flow", {"page": 0, "bbox": [10, 0, 5, 10]}, None),
    ("region_not_flow", {"page": 0, "bbox": [0, 10, 5, 0]}, None),
    ("region_not_flow", {"page": 0, "bbox": [0, 0, 5]}, None),
    ("region_not_flow", {"page": 0, "bbox": [0, 0, 5, "9"]}, None),
    ("region_not_flow", {"page": -1, "bbox": [0, 0, 5, 5]}, None),
    ("region_not_flow", {"page": True, "bbox": [0, 0, 5, 5]}, None),
    ("region_not_flow", {"page": 1.0, "bbox": [0, 0, 5, 5]}, None),
    ("region_not_flow", {"page": None, "bbox": [0, 0, 5, 5]}, None),
    ("url", {"url": "u"}, -1),
])
def test_param_values_validated(ttype, params, page):
    with pytest.raises(ValidationError):
        BenchTest.make(ttype, params, page=page, **KW)


def test_value_validation_accepts_edges():
    BenchTest.make("ref_count", {"n": 0}, page=0, **KW)
    BenchTest.make("region_not_flow", {"page": 0, "bbox": [5, 5, 5, 5]}, **KW)
    BenchTest.make("heading", {"title": "T", "level": 0, "number": None}, **KW)
    with pytest.raises(ValidationError):
        BenchTest.make("url", {"url": "u"}, max_diffs=-1, **KW)


def test_region_not_flow_requires_page():
    with pytest.raises(ValidationError, match="page"):
        BenchTest.make("region_not_flow", {"bbox": [0, 0, 10, 10]}, page=0, **KW)
    assert TEST_PARAMS["region_not_flow"] == (frozenset({"page", "bbox"}), frozenset())
    a = BenchTest.make("region_not_flow", {"page": 0, "bbox": [0, 0, 10, 10]}, page=0, **KW)
    b = BenchTest.make("region_not_flow", {"page": 1, "bbox": [0, 0, 10, 10]}, page=1, **KW)
    assert a.id != b.id  # the same box on two pages gives two tests


def test_every_param_has_a_kind():
    names = {k for req, opt in TEST_PARAMS.values() for k in req | opt}
    assert names <= set(PARAM_KINDS)


def test_figure_has_no_bbox_param():
    t = BenchTest.make("figure", {"label": "Figure 1", "caption_start": "Figure 1: A"}, **KW)
    assert t.params == {"label": "Figure 1", "caption_start": "Figure 1: A"}
    assert TEST_PARAMS["figure"] == (frozenset({"label", "caption_start"}), frozenset())
    with pytest.raises(ValidationError):
        BenchTest.make("figure", {"label": "Figure 1", "caption_start": "Figure 1: A",
                                  "bbox": [1, 2, 3, 4]}, **KW)
    with pytest.raises(ValidationError):
        BenchTest.make("figure", {"label": "Figure 1", "caption_start": "Figure 1: A",
                                  "bbox": None}, **KW)


def test_unknown_type_rejected():
    with pytest.raises(ValidationError):
        BenchTest.make("bogus", {"text": "x"}, **KW)


def test_unknown_field_rejected():
    d = BenchTest.make("url", {"url": "u"}, **KW).model_dump()
    d["extra"] = True
    with pytest.raises(ValidationError):
        BenchTest.model_validate(d)


def test_bad_pdf_id_and_source_rejected():
    with pytest.raises(ValidationError):
        BenchTest.make("url", {"url": "u"}, paper_id="p", pdf_id="other")
    with pytest.raises(ValidationError):
        BenchTest.make("url", {"url": "u"}, source="robot", **KW)


def test_make_defaults_and_options():
    t = BenchTest.make("url", {"url": "u"}, **KW)
    assert (t.page, t.tags, t.source, t.verified, t.max_diffs) == (None, [], "auto", False, 0)
    t2 = BenchTest.make("url", {"url": "u"}, page=3, tags=("split:dev",), source="manual",
                        verified=True, max_diffs=2, **KW)
    assert (t2.page, t2.tags, t2.source, t2.verified, t2.max_diffs) == \
        (3, ["split:dev"], "manual", True, 2)
    assert t2.id == t.id  # page/tags/flags are not part of the id


def test_id_formula_and_determinism():
    params = {"text": "héllo"}
    t = BenchTest.make("text_present", params, **KW)
    expect = hashlib.sha1(canonical_json(["attention", "arxiv", "text_present", params])
                          .encode("utf-8")).hexdigest()[:12]
    assert t.id == expect
    assert BenchTest.make("text_present", dict(params), **KW).id == t.id
    assert canonical_json({"b": 1, "a": "é"}) == '{"a":"é","b":1}'


def test_id_changes_with_each_input():
    base = BenchTest.make("text_absent", {"text": "x"}, **KW).id
    assert BenchTest.make("text_absent", {"text": "x"}, paper_id="other", pdf_id="arxiv").id != base
    assert BenchTest.make("text_absent", {"text": "x"}, paper_id="attention",
                          pdf_id="venue").id != base
    assert BenchTest.make("text_present", {"text": "x"}, **KW).id != base
    assert BenchTest.make("text_absent", {"text": "y"}, **KW).id != base


def test_id_independent_of_param_key_order():
    a = BenchTest.make("order", {"before": "a", "after": "b"}, **KW)
    b = BenchTest.make("order", {"after": "b", "before": "a"}, **KW)
    assert a.id == b.id


def test_dump_load_sorted(tmp_path):
    tests = [
        BenchTest.make("url", {"url": "u"}, page=2, **KW),
        BenchTest.make("text_present", {"text": "b"}, page=1, **KW),
        BenchTest.make("text_present", {"text": "a"}, page=None, **KW),
        BenchTest.make("figure", {"label": "Figure 1", "caption_start": "c"}, page=0, **KW),
    ]
    p = tmp_path / "sub" / "tests.arxiv.jsonl"
    dump_tests(tests, p)
    lines = p.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4 and all(json.loads(x) for x in lines)
    loaded = load_tests(p)
    assert [(t.type, t.page) for t in loaded] == \
        [("figure", 0), ("text_present", None), ("text_present", 1), ("url", 2)]
    assert sorted(loaded, key=lambda t: t.id) == sorted(tests, key=lambda t: t.id)


def test_load_skips_blank_lines(tmp_path):
    t = BenchTest.make("url", {"url": "u"}, **KW)
    p = tmp_path / "t.jsonl"
    p.write_text("\n" + t.model_dump_json() + "\n\n", encoding="utf-8")
    assert load_tests(p) == [t]


def test_load_rejects_duplicate_ids(tmp_path):
    t = BenchTest.make("url", {"url": "u"}, **KW)
    p = tmp_path / "t.jsonl"
    p.write_text(t.model_dump_json() + "\n" + t.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=t.id):
        load_tests(p)


def test_load_expect_pair(tmp_path):
    t = BenchTest.make("url", {"url": "u"}, **KW)
    p = tmp_path / "t.jsonl"
    dump_tests([t], p)
    assert load_tests(p, expect=("attention", "arxiv")) == [t]
    with pytest.raises(ValueError, match="venue"):
        load_tests(p, expect=("attention", "venue"))
    with pytest.raises(ValueError, match="other"):
        load_tests(p, expect=("other", "arxiv"))


# ---------------------------------------------------------------- overrides

def test_overrides_load(tmp_path):
    t = BenchTest.make("url", {"url": "u"}, **KW)
    p = tmp_path / "overrides.yaml"
    p.write_text(
        "drop: [aaa]\n"
        "edit: {bbb: {text: fixed}}\n"
        f"add:\n  - {t.model_dump_json()}\n"
        "verify: [ccc]\n", encoding="utf-8")
    o = Overrides.load(p)
    assert o.drop == ["aaa"] and o.edit == {"bbb": {"text": "fixed"}} and o.verify == ["ccc"]
    assert o.add == [t]
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    assert Overrides.load(empty) == Overrides()
    with pytest.raises(ValidationError):
        Overrides.model_validate({"bogus": []})


def test_overrides_with_figure_bboxes_rejected(tmp_path):
    p = tmp_path / "overrides.yaml"
    p.write_text("figure_bboxes:\n  Figure 1: {page: 2, bbox: [1, 2, 3, 4]}\n",
                 encoding="utf-8")
    with pytest.raises(ValidationError):
        Overrides.load(p)


def test_apply_overrides_all_steps():
    keep = BenchTest.make("text_present", {"text": "keep"}, **KW)
    gone = BenchTest.make("text_present", {"text": "gone"}, **KW)
    edited = BenchTest.make("text_present", {"text": "typo"}, **KW)
    added = BenchTest.make("url", {"url": "https://x"}, **KW)
    ov = Overrides(drop=[gone.id, "nope1"], edit={edited.id: {"text": "fixed"}, "nope2": {}},
                   verify=[keep.id, "nope3", "nope1"], add=[added])
    inputs = [keep, gone, edited]
    snapshot = [t.model_copy(deep=True) for t in inputs]
    out, unknown = apply_overrides(inputs, ov, **KW)

    assert inputs == snapshot  # inputs not mutated
    assert unknown == ["nope1", "nope2", "nope3"]
    by_id = {t.id: t for t in out}
    assert gone.id not in by_id and len(out) == 3
    assert by_id[edited.id].params == {"text": "fixed"}  # keeps original id
    assert by_id[keep.id].verified
    assert out[-1].id == added.id and out[-1].source == "manual"
    assert added.source == "auto"


def test_apply_overrides_order_drop_before_edit_and_add_last():
    t = BenchTest.make("text_present", {"text": "x"}, **KW)
    ov = Overrides(drop=[t.id], edit={t.id: {"text": "y"}}, verify=[t.id])
    out, unknown = apply_overrides([t], ov, **KW)
    assert out == [] and unknown == []


def test_apply_overrides_edit_revalidates():
    t = BenchTest.make("text_present", {"text": "x"}, **KW)
    with pytest.raises(ValidationError):
        apply_overrides([t], Overrides(edit={t.id: {"bogus": 1}}), **KW)
    with pytest.raises(ValidationError):
        apply_overrides([t], Overrides(edit={t.id: {"text": " "}}), **KW)


def test_apply_overrides_add_is_not_verified_by_verify_list():
    added = BenchTest.make("url", {"url": "u"}, **KW)
    out, unknown = apply_overrides([], Overrides(add=[added], verify=[added.id]), **KW)
    assert out[0].verified is False and unknown == [added.id]


def test_apply_overrides_add_only_for_own_pdf():
    arx = BenchTest.make("url", {"url": "a"}, paper_id="attention", pdf_id="arxiv")
    ven = BenchTest.make("url", {"url": "v"}, paper_id="attention", pdf_id="venue")
    ov = Overrides(add=[arx, ven])
    out_a, _ = apply_overrides([], ov, paper_id="attention", pdf_id="arxiv")
    out_v, _ = apply_overrides([], ov, paper_id="attention", pdf_id="venue")
    assert [t.id for t in out_a] == [arx.id] and [t.id for t in out_v] == [ven.id]


def test_apply_overrides_add_foreign_paper_raises():
    other = BenchTest.make("url", {"url": "a"}, paper_id="bert", pdf_id="arxiv")
    with pytest.raises(ValueError, match="bert"):
        apply_overrides([], Overrides(add=[other]), **KW)
    # also when the entry is for the other pdf_id
    other_v = BenchTest.make("url", {"url": "a"}, paper_id="bert", pdf_id="venue")
    with pytest.raises(ValueError, match="bert"):
        apply_overrides([], Overrides(add=[other_v]), **KW)


def test_apply_overrides_duplicate_id_raises():
    t = BenchTest.make("url", {"url": "u"}, **KW)
    with pytest.raises(ValueError, match=t.id):
        apply_overrides([t], Overrides(add=[t]), **KW)


# ---------------------------------------------------------------- gold

def _gold() -> GoldDoc:
    return GoldDoc(
        paper_id="attention", arxiv_id="1706.03762", html_source_url="https://arxiv.org/html/x",
        title="Attention", authors=[GoldAuthor(name="A", emails=["a@x.org"])],
        elements=[GoldElement(id="S1", kind="heading", section_path=["Introduction"],
                              level=1, number="1", text="Introduction", fragments=[],
                              in_appendix=False)],
        tables=[GoldTable(id="T1", label="Table 1", caption="c", n_rows=1, n_cols=1,
                          header_rows=1, cells=[GoldCell(r=0, c=0, rs=1, cs=1, text="a",
                                                         has_math=False, is_header=True)],
                          in_appendix=False, nested=False)],
        figures=[GoldFigure(id="F1", label="Figure 1", caption="c", in_appendix=False)],
        footnotes=[GoldFootnote(id="footnote1", mark="1", text="t", context_before="w",
                                in_="body")],
        equations=[GoldEquation(id="E1", number=None, latex="x")],
        references=[GoldReference(id="bib.bib1", index=0, label="[1]", raw="r", title=None,
                                  year="2017", first_author_surname=None, fields_source="bbl")],
        citations=[GoldCitation(id="c1", context_before="as in", ref_ids=["bib.bib1"],
                                element_id="S1")],
        urls=["https://x"], conversion_errors=0,
    )


def test_gold_footnote_alias():
    fn = GoldFootnote(in_="body", id="f", mark="1", text="t", context_before="w")
    d = json.loads(fn.model_dump_json())
    assert d["in"] == "body" and "in_" not in d
    assert fn.model_dump()["in"] == "body"
    assert GoldFootnote.model_validate_json(fn.model_dump_json()) == fn
    assert GoldFootnote.model_validate({"id": "f", "mark": "1", "text": "t",
                                        "context_before": "w", "in": "table"}).in_ == "table"
    with pytest.raises(ValidationError):
        GoldFootnote(in_="sidebar", id="f", mark="1", text="t", context_before="w")


def test_gold_doc_roundtrip():
    g = _gold()
    s = g.model_dump_json()
    assert '"in":"body"' in s
    assert GoldDoc.model_validate_json(s) == g


def test_gold_rejects_unknown_fields():
    d = _gold().model_dump(mode="json")
    d["extra"] = 1
    with pytest.raises(ValidationError):
        GoldDoc.model_validate(d)
    with pytest.raises(ValidationError):
        GoldElement(id="x", kind="table", section_path=[], level=None, number=None,
                    text="", fragments=[], in_appendix=False)


def test_heading_depth_param_not_in_test_id() -> None:
    """PKG-75: `depth` was added to heading tests after they existed; the id is that of
    the same test without it, and it is validated as an int >= 1."""
    base = {"title": "T", "level": 4, "number": None, "parent_title": "S"}
    a = BenchTest.make("heading", base, **KW)
    b = BenchTest.make("heading", {**base, "depth": 2}, **KW)
    assert a.id == b.id and b.params["depth"] == 2
    assert BenchTest.make("heading", {**base, "depth": 3}, **KW).id == a.id
    with pytest.raises(ValueError):
        BenchTest.make("heading", {**base, "depth": 0}, **KW)
    # other types keep every param in the id
    t1 = BenchTest.make("reference", {"title": "R", "index": 1}, **KW)
    t2 = BenchTest.make("reference", {"title": "R", "index": 2}, **KW)
    assert t1.id != t2.id


def test_heading_number_printed_param_not_in_test_id() -> None:
    """PKG-89: `number_printed` (the label printed on the heading line, "" allowed) is not
    part of the test id; any string is valid, a non-string is not."""
    base = {"title": "T", "level": 2, "number": "II-A", "parent_title": "S", "depth": 2}
    a = BenchTest.make("heading", base, **KW)
    for v in ("A.", "", "Appendix B"):
        b = BenchTest.make("heading", {**base, "number_printed": v}, **KW)
        assert b.id == a.id and b.params["number_printed"] == v
    with pytest.raises(ValueError):
        BenchTest.make("heading", {**base, "number_printed": 3}, **KW)
    # None (optional param) is accepted like the other optional params
    assert BenchTest.make("heading", {**base, "number_printed": None}, **KW).id == a.id
