"""Figure/table hints (package 17, DESIGN §6.5 as reduced by user direction).

There is no geometry-based region detection: figures and tables come from the VLM.
The rule stage only provides caption hints (`layout.rules.caption_kind`) and
embedded-image counts; the region-candidate contract was removed (PKG-32).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from paperparse import textnorm
from paperparse.config import Config
from paperparse.context import ParseContext
from paperparse.layout.regions import Region, caption_hints, image_counts
from paperparse.pipeline import _new_document
from paperparse.stages import extract as extract_stage
from paperparse.stages import rule_roles as rule_roles_stage
from paperparse.stages import segment as segment_stage

REPO = Path(__file__).resolve().parent.parent


def run_roles(pdf: Path) -> ParseContext:
    ctx = ParseContext(pdf_path=Path(pdf), config=Config(use_llm=False), llm=None)
    extract_stage.run(ctx)
    assert ctx.atoms is not None
    ctx.lexicon = textnorm.build_lexicon(ln.text for p in ctx.atoms.pages for ln in p.lines)
    ctx.doc = _new_document(ctx)
    segment_stage.run(ctx)
    rule_roles_stage.run(ctx)
    return ctx


@pytest.fixture(scope="module")
def two_col(synth_two_col):
    pdf, spec = synth_two_col
    return run_roles(pdf), spec


@pytest.fixture(scope="module")
def att():
    path = REPO / "papers" / "attention.pdf"
    if not path.exists():
        pytest.skip("papers/attention.pdf is missing")
    return run_roles(path)


def test_no_region_candidate_contract():
    assert not hasattr(ParseContext(pdf_path=Path("x.pdf"), config=Config(), llm=None),
                       "candidates")
    src = REPO / "src" / "paperparse"
    for path in src.rglob("*.py"):
        if "bench" in path.relative_to(src).parts:
            continue
        text = path.read_text(encoding="utf-8")
        assert "RegionCandidate" not in text and ".candidates" not in text, path
    r = Region(kind="figure", label=None, page=0, bbox_vlm=None, caption_ids=[],
               content_ids=[])
    assert r.candidate_ids == [] and r.panels == []


def test_synth_caption_hints(two_col):
    ctx, spec = two_col
    assert ctx.doc is not None
    hints = caption_hints(ctx.doc)
    assert sorted(hints) == [1]
    got = [(h.kind, h.label, h.number) for h in hints[1]]
    assert got == [("figure", "Figure 1", "1"), ("table", "Table 1", "1")]  # top-down
    fig = hints[1][0]
    assert ctx.doc.block(fig.block_id).text == spec.figure_caption
    assert fig.bbox[1] > spec.figure_bbox[3]  # caption sits below the figure
    assert ctx.doc.block(fig.block_id).role == "figure_caption"


def test_synth_image_counts(two_col):
    ctx, _ = two_col
    assert ctx.atoms is not None
    assert image_counts(ctx.atoms) == {0: 0, 1: 1}


@pytest.mark.needs_paper
def test_attention_caption_hints_and_images(att):
    hints = caption_hints(att.doc)
    labels = {h.label: h.page for hs in hints.values() for h in hs}
    assert labels == {"Figure 1": 2, "Figure 2": 3, "Table 1": 5, "Table 2": 7,
                      "Table 3": 8, "Table 4": 9, "Figure 3": 12, "Figure 4": 13,
                      "Figure 5": 14}
    counts = image_counts(att.atoms)
    assert counts[2] == 1 and counts[3] == 2
    assert sum(counts.values()) == 3  # figures 3-5 are vector drawings, not images
