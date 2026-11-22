"""Unit tests for paperparse.bench.baselines (no LLM server, no network)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from paperparse.bench.baselines import (
    LLM_SYSTEMS,
    SYSTEMS,
    VLM_MARKDOWN_PROMPT,
    VLM_PROMPT_VERSION,
    VLM_STAGE,
    baseline_paperparse_rules,
    baseline_pymupdf4llm,
    baseline_pymupdf_raw,
    baseline_vlm_markdown,
    clean_markdown_text,
    first_pages_copy,
    markdown_to_document,
)
from paperparse.llm import FakeLLM
from paperparse.model import Document
from paperparse.textnorm import squash

REPO = Path(__file__).resolve().parent.parent

PAGE0 = """# A **Synthetic** Paper

Ada *Example* and Bob _Sample_

## 1 Introduction

We study $x^2 + y_i$ under **bold** and *italic* and __strong__ text.
It continues on a second line of the same paragraph.[^1]

[^1]: This is the first footnote text.
"""

PAGE1 = """### 1.1 Details

Table 2: Synthetic results.

| Model | BLEU |
|---|---:|
| Base | **27.3** |
| Big | 28.4 |

[FIGURE: Figure 3: A synthetic figure.]

Closing paragraph with snake_case_name kept.
"""


@pytest.fixture(scope="module")
def md_doc(synth_two_col) -> Document:
    path, _ = synth_two_col
    return markdown_to_document([PAGE0, PAGE1], path)


def test_markdown_flow_blocks_order_and_levels(md_doc: Document) -> None:
    flow = md_doc.flow_blocks()
    got = [(b.role, b.level, b.page, b.text) for b in flow]
    assert got == [
        ("heading", 1, 0, "A Synthetic Paper"),
        ("paragraph", None, 0, "Ada Example and Bob Sample"),
        ("heading", 2, 0, "1 Introduction"),
        ("paragraph", None, 0, "We study x^2 + y_i under bold and italic and strong text.\n"
                               "It continues on a second line of the same paragraph.[^1]"),
        ("heading", 3, 1, "1.1 Details"),
        ("paragraph", None, 1, "Table 2: Synthetic results."),
        ("paragraph", None, 1, "Closing paragraph with snake_case_name kept."),
    ]
    assert [b.order for b in flow] == list(range(7))
    assert [b.id for b in flow][:2] == ["p000-b000", "p000-b001"]
    assert flow[4].id == "p001-b000"


def test_markdown_block_fields(md_doc: Document) -> None:
    for b in md_doc.blocks:
        assert b.bbox == (0, 0, 0, 0)
        assert b.raw_lines == [b.text]
        assert b.line_ids == [] and b.line_starts == [0]
        assert b.provenance.source == "text_layer" and not b.provenance.verified
    assert len(md_doc.pages) == 2 and md_doc.source.n_pages == 2


def test_markdown_table(md_doc: Document) -> None:
    assert len(md_doc.tables) == 1
    t = md_doc.tables[0]
    assert t.label == "Table 2" and t.number == "2"
    assert (t.n_rows, t.n_cols, t.header_rows) == (3, 2, 1)
    assert t.structure_source == "rules" and t.page == 1 and t.bbox == (0, 0, 0, 0)
    grid = {(c.r, c.c): c.text for c in t.cells}
    assert grid == {(0, 0): "Model", (0, 1): "BLEU", (1, 0): "Base", (1, 1): "27.3",
                    (2, 0): "Big", (2, 1): "28.4"}
    assert all(not c.grounded for c in t.cells)
    assert [c.is_header for c in t.cells] == [True, True, False, False, False, False]
    assert not any("|" in b.text for b in md_doc.blocks)


def test_markdown_footnote_and_figure(md_doc: Document) -> None:
    assert len(md_doc.footnotes) == 1
    fn = md_doc.footnotes[0]
    assert (fn.marker, fn.text, fn.page) == ("1", "This is the first footnote text.", 0)
    assert len(md_doc.figures) == 1
    fig = md_doc.figures[0]
    assert fig.caption_text == "Figure 3: A synthetic figure."
    assert (fig.label, fig.number, fig.page) == ("Figure 3", "3", 1)
    flow = md_doc.flow_text()
    assert "FIGURE" not in flow and "first footnote" not in flow


def test_table_label_after_and_none(synth_two_col) -> None:
    path, _ = synth_two_col
    md = "| a | b |\n| --- | --- |\n| 1 | 2 |\n\nTable 7: Caption below.\n\n| c |\n|---|\n| 3 |"
    doc = markdown_to_document([md], path)
    assert [t.label for t in doc.tables] == ["Table 7", "Table 7"]
    doc = markdown_to_document(["Just text.\n\n| c |\n|---|\n| 3 |"], path)
    assert doc.tables[0].label is None and doc.tables[0].n_rows == 2


def test_units_split_without_blank_lines(synth_two_col) -> None:
    path, _ = synth_two_col
    md = "# Title\nBody line.\n[^a]: note\n| x | y |\n|---|---|\n| 1 | 2 |\n[FIGURE: Fig. 2 Cap]"
    doc = markdown_to_document([md], path)
    assert [(b.role, b.text) for b in doc.flow_blocks()] == [("heading", "Title"),
                                                            ("paragraph", "Body line.")]
    assert [f.marker for f in doc.footnotes] == ["a"]
    assert len(doc.tables) == 1 and doc.figures[0].label == "Figure 2"


def test_fence_stripped_and_too_many_pages(synth_two_col) -> None:
    path, _ = synth_two_col
    doc = markdown_to_document(["```markdown\n# H\n\npara\n```"], path)
    assert [b.text for b in doc.flow_blocks()] == ["H", "para"]
    with pytest.raises(ValueError):
        markdown_to_document(["a", "b", "c"], path)


@pytest.mark.parametrize("src,want", [
    ("**bold** and *it* and _em_", "bold and it and em"),
    ("***both***", "both"),
    ("$\\alpha$ and $$x$$", "\\alpha and x"),
    ("costs \\$5", "costs $5"),
    ("snake_case and x_i and 2 * 3 * 4", "snake_case and x_i and 2 * 3 * 4"),
])
def test_clean_markdown_text(src: str, want: str) -> None:
    assert clean_markdown_text(src) == want


def test_pymupdf_raw_contains_flow(synth_two_col) -> None:
    path, spec = synth_two_col
    doc = baseline_pymupdf_raw(path)
    flow = squash(doc.flow_text())
    missing = [s for s in spec.flow if squash(s) not in flow]
    assert not missing
    assert all(b.role == "paragraph" and b.order is not None for b in doc.blocks)
    assert all(b.bbox[2] > b.bbox[0] and b.bbox[3] > b.bbox[1] for b in doc.blocks)
    assert len({b.id for b in doc.blocks}) == len(doc.blocks)
    assert all("  " not in b.text and "\n" not in b.text for b in doc.blocks)


def test_vlm_markdown_with_fake_llm(synth_two_col) -> None:
    path, _ = synth_two_col
    pages = ["# Intro\n\nHello *world*.", "| a |\n|---|\n| 1 |"]
    llm = FakeLLM(list(pages))
    doc = baseline_vlm_markdown(path, llm)
    assert len(llm.calls) == 2
    for call in llm.calls:
        assert call["stage"] == VLM_STAGE and call["prompt_version"] == VLM_PROMPT_VERSION
        assert call["think"] is False and call["max_tokens"] == 8192
        assert call["temperature"] == 0.0
        content = call["messages"][0]["content"]
        assert content[0]["type"] == "image_url"
        assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
        assert content[1] == {"type": "text", "text": VLM_MARKDOWN_PROMPT}
    assert [b.text for b in doc.flow_blocks()] == ["Intro", "Hello world."]
    assert len(doc.tables) == 1 and doc.tables[0].page == 1
    assert doc.pipeline.prompt_versions == {VLM_STAGE: VLM_PROMPT_VERSION}
    assert doc.pipeline.llm_stats[VLM_STAGE]["calls"] == 2


def test_vlm_prompt_is_verbatim_from_smoke_probe() -> None:
    src = (REPO / "scripts/probes/smoke.py").read_text(encoding="utf-8")
    ns: dict = {}
    start = src.index("prompt = (")
    end = src.index(")\n", start) + 1
    exec(src[start:end], ns)  # noqa: S102 - our own probe script
    assert ns["prompt"] == VLM_MARKDOWN_PROMPT


def test_paperparse_rules(synth_two_col) -> None:
    path, spec = synth_two_col
    doc = baseline_paperparse_rules(path)
    assert doc.pipeline.model_tag is None and doc.pipeline.llm_stats == {}
    assert squash(spec.title) in squash(doc.flow_text())


def test_pymupdf4llm_runs(synth_two_col) -> None:
    path, spec = synth_two_col
    doc = baseline_pymupdf4llm(path)
    assert len(doc.pages) == 2 and doc.flow_blocks()
    assert squash("Introduction") in squash(doc.flow_text())


def test_first_pages_copy(synth_two_col, tmp_path: Path) -> None:
    path, _ = synth_two_col
    out = first_pages_copy(path, tmp_path / "x" / "one.pdf", 1)
    with pymupdf.open(out) as d:
        assert d.page_count == 1
    out = first_pages_copy(path, tmp_path / "all.pdf", 99)
    with pymupdf.open(out) as d:
        assert d.page_count == 2


def test_systems_registry() -> None:
    assert set(SYSTEMS) == {"pymupdf_raw", "pymupdf4llm", "vlm_markdown",
                            "paperparse_rules", "paperparse"}
    assert LLM_SYSTEMS <= set(SYSTEMS)


# ---------------------------------------------------------------- PKG-20261116-39

def test_markdown_sections_from_headings(md_doc: Document) -> None:
    secs = {s.title: s for s in md_doc.sections}
    assert list(secs) == ["A Synthetic Paper", "1 Introduction", "1.1 Details"]
    top, intro, det = secs["A Synthetic Paper"], secs["1 Introduction"], secs["1.1 Details"]
    assert (top.level, intro.level, det.level) == (1, 2, 3)
    assert intro.parent == top.id and det.parent == intro.id and top.parent is None
    assert top.children == [intro.id] and intro.children == [det.id]
    blocks = {b.id: b for b in md_doc.blocks}
    assert [blocks[i].text for i in intro.block_ids][0].startswith("We study")
    assert all(blocks[i].section_id == det.id for i in det.block_ids)
    assert blocks[det.heading_block_id].section_id == det.id
    assert [blocks[i].text for i in top.block_ids] == ["Ada Example and Bob Sample"]


def test_markdown_baseline_passes_heading_and_in_section(synth_two_col) -> None:
    from paperparse.bench.predview import PredView
    from paperparse.bench.schema import BenchTest
    from paperparse.bench.score import score_test

    path, _ = synth_two_col
    doc = markdown_to_document(
        ["# 1 Introduction\n\nIntro text about parsing papers.\n\n## 1.1 Data\n\n"
         "We use a corpus of papers.", "# 2 Method\n\nOur method is simple."], path)

    def t(type_: str, **params) -> BenchTest:
        return BenchTest.make(type_, params, paper_id="p", pdf_id="arxiv")
    view = PredView(doc)
    for test in [t("heading", title="Data", level=2, number="1.1", parent_title="Introduction"),
                 t("heading", title="Method", level=1),
                 t("in_section", text="We use a corpus", section_title="Data"),
                 t("in_section", text="We use a corpus", section_title="Introduction"),
                 t("in_section", text="Our method is simple", section_title="Method")]:
        r = score_test(test, view)
        assert r.passed is True, (test.params, r.detail)
    r = score_test(t("heading", title="Data", level=2, parent_title="Introduction"), view)
    assert r.subchecks["level"] is True and r.subchecks["parent"] is True
    assert score_test(t("in_section", text="Our method is simple", section_title="Data"),
                      view).passed is False


def test_block_provenance_by_baseline(synth_two_col) -> None:
    path, _ = synth_two_col
    vlm = baseline_vlm_markdown(path, FakeLLM(["# Intro\n\nHello.", "Text."]))
    assert vlm.blocks and all(b.provenance.source == "ocr" for b in vlm.blocks)
    assert all(b.provenance.source == "text_layer" for b in baseline_pymupdf_raw(path).blocks)
    assert all(b.provenance.source == "text_layer"
               for b in markdown_to_document(["# A\n\nb"], path).blocks)


def test_stats_delta_keeps_stage_with_only_failed_attempts():
    from paperparse.bench.baselines import stats_delta

    before = {"a": {"calls": 1, "attempts": 1, "failed_attempts": 0}}
    after = {"a": {"calls": 1, "attempts": 3, "failed_attempts": 2},
             "b": {"calls": 0, "attempts": 0}, "c": {"calls": 2}}
    d = stats_delta(before, after)
    assert set(d) == {"a", "c"}
    assert d["a"] == {"calls": 0, "attempts": 2, "failed_attempts": 2}
