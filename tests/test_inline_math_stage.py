"""PKG-116: stage `inline_math` (proposal records -> `latex` on math annotations)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from pydantic import ValidationError

from paperparse.config import Config
from paperparse.context import ParseContext
from paperparse.inline_overlay import guard
from paperparse.model import (
    Block,
    Document,
    FontSummary,
    InlineAnn,
    Page,
    PipelineInfo,
    Provenance,
    SourceInfo,
)
from paperparse.pipeline import STAGES, parse
from paperparse.stages import inline_math as stage

SHA = "cd" * 32
MODEL = "ocr-x"
MANIFEST = {"model": MODEL, "display_name": "OCR X", "source": "org/ocr-x",
            "revision": "0123456789abcdef", "license_name": "Some Licence",
            "license_url": "https://example.org/LICENSE", "license_sha256": "ef" * 32}


def blk(i: int, text: str, role: str = "paragraph", order: int | None = 0, page: int = 0,
        anns: list[InlineAnn] | None = None) -> Block:
    return Block(id=f"p{page:03d}-b{i:03d}", page=page, bbox=(0, 0, 1, 1), role=role, text=text,
                 raw_lines=[text], line_ids=[], line_starts=[0], order=order, anns=anns or [],
                 font=FontSummary(name="f", size=10, bold=False, italic=False),
                 provenance=Provenance(source="text_layer"))


def mkdoc(*blocks: Block, n_pages: int = 1) -> Document:
    d = Document.empty(
        SourceInfo(path="x.pdf", sha256=SHA, n_pages=n_pages, pdf_metadata={},
                   has_text_layer=True),
        PipelineInfo(version="0", model_tag=None, config_hash="h", prompt_versions={},
                     stage_methods={}, llm_stats={}))
    d.pages = [Page(index=i, width=600, height=800, rotation=0, text_layer="native", zones=[])
               for i in range(n_pages)]
    d.blocks = list(blocks)
    return d


def cfg_on(root: Path, k: int = 2) -> Config:
    return Config(inline_math={"source": "proposal", "proposal_dir": str(root),
                               "proposal_model": MODEL, "context_tokens": k})


def write_props(root: Path, pages: dict[int, list[str]], manifest: dict | None = MANIFEST,
                cats: dict[int, list[str]] | None = None) -> Path:
    d = root / SHA / MODEL
    d.mkdir(parents=True, exist_ok=True)
    for pg, texts in pages.items():
        cs = (cats or {}).get(pg) or ["text"] * len(texts)
        rec = {"model": MODEL, "revision": MANIFEST["revision"], "page": pg,
               "elements": [{"cat": c, "text": t} for c, t in zip(cs, texts)]}
        (d / f"p{pg:04d}.json").write_text(json.dumps(rec), encoding="utf-8")
    if manifest is not None:
        (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return d


def run(doc: Document, cfg: Config) -> ParseContext:
    ctx = ParseContext(pdf_path=Path("x.pdf"), config=cfg, llm=None)
    ctx.doc = doc
    stage.run(ctx)
    return ctx


def diag(doc: Document, code: str):
    return [d for d in doc.diagnostics if d.code == code]


def overlay_summary(doc: Document) -> dict:
    (d,) = diag(doc, "inline_math_overlay")
    assert d.severity == "info" and d.stage == "inline_math"
    return json.loads(d.message)


def latex_anns(doc: Document) -> list[tuple[str, int, int, str]]:
    return [(b.id, a.start, a.end, a.latex) for b in doc.blocks for a in b.anns
            if a.latex is not None]


# ---------------------------------------------------------------- position, config

def test_stage_after_insights_directly_before_verify():
    names = [n for n, _ in STAGES]
    assert names.index("inline_math") == names.index("insights") + 1
    assert names[-1] == "verify" and names[-2] == "inline_math"


def test_config_defaults_and_validation():
    c = Config().inline_math  # PKG-127: default "proposal" / "chandra-2" (was "off" / None)
    assert (c.source, c.proposal_dir, c.proposal_model, c.context_tokens) == \
        ("proposal", "cache/proposals", "chandra-2", 2)
    with pytest.raises(ValidationError):
        Config(inline_math={"source": "proposal", "proposal_model": None})  # no proposal_model
    with pytest.raises(ValidationError):
        Config(inline_math={"context_tokens": 0})


# ---------------------------------------------------------------- key off / missing inputs

def test_key_off_is_a_no_op(tmp_path):
    write_props(tmp_path, {0: [r"for every $x \le 3$ we have y"]})
    doc = mkdoc(blk(0, "for every x ≤ 3 we have y"))
    before = doc.model_dump_json()
    ctx = run(doc, Config(inline_math={"source": "off", "proposal_dir": str(tmp_path),
                                       "proposal_model": MODEL}))
    assert doc.model_dump_json() == before
    assert ctx.stage_methods == {} and doc.diagnostics == []


def test_missing_proposal_pages(tmp_path):
    write_props(tmp_path, {0: [r"for every $x \le 3$ we have y"]})
    doc = mkdoc(blk(0, "for every x ≤ 3 we have y"), blk(0, "so z is here", page=1),
                n_pages=2)
    run(doc, cfg_on(tmp_path))
    (d,) = diag(doc, "inline_math_no_proposal")
    assert d.severity == "info" and d.page == 1
    assert overlay_summary(doc)["accepted"] == 1


def test_no_proposals_at_all(tmp_path):
    # PKG-127: no proposal directory -> ONE document-level diagnostic (no page) and nothing else
    doc = mkdoc(blk(0, "for every x ≤ 3 we have y"), n_pages=2)
    before = doc.model_dump(exclude={"diagnostics"})
    ctx = run(doc, cfg_on(tmp_path))
    (d,) = doc.diagnostics
    assert (d.code, d.severity, d.stage, d.page, d.block_id) == \
        ("inline_math_no_proposal", "info", "inline_math", None, None)
    assert doc.model_dump(exclude={"diagnostics"}) == before
    assert doc.pipeline.inline_math is None and ctx.stage_methods == {}


@pytest.mark.parametrize("files", [{}, {"manifest.json": json.dumps(MANIFEST)},
                                   {"notes.txt": "x", "q0000.json": "{}"}])
def test_proposal_directory_without_page_records(tmp_path, files):
    # PKG-127: the directory exists but holds no `p*.json` record -> the same single diagnostic
    d = tmp_path / SHA / MODEL
    d.mkdir(parents=True)
    for name, text in files.items():
        (d / name).write_text(text, encoding="utf-8")
    doc = mkdoc(blk(0, "for every x ≤ 3 we have y"), blk(0, "so z is here", page=1),
                n_pages=2)
    run(doc, cfg_on(tmp_path))
    assert [(x.code, x.page) for x in doc.diagnostics] == [("inline_math_no_proposal", None)]
    assert latex_anns(doc) == [] and doc.pipeline.inline_math is None


def test_missing_pages_next_to_records_keep_the_page_diagnostic(tmp_path):
    # PKG-127: once one page record exists, every page without one keeps its own diagnostic
    write_props(tmp_path, {1: [r"so $\alpha$ holds here now"]})
    doc = mkdoc(blk(0, "for every x ≤ 3 we have y"), blk(0, "so α holds here now", page=1),
                blk(0, "and w", page=2), n_pages=3)
    run(doc, cfg_on(tmp_path))
    assert [x.page for x in diag(doc, "inline_math_no_proposal")] == [0, 2]
    # the page with a record is still read: its item is accepted and counted
    assert latex_anns(doc) == [("p001-b000", 3, 4, r"\alpha")]
    s = overlay_summary(doc)
    assert s["items"] == 1 and s["accepted"] == 1
    assert sum(s[c] for c in stage.REJECT_CLASSES) == 0
    assert doc.pipeline.inline_math is not None and doc.pipeline.inline_math.n_latex == 1


def test_unreadable_proposal_is_missing(tmp_path):
    d = write_props(tmp_path, {0: ["x"]})
    (d / "p0000.json").write_text("{not json", encoding="utf-8")
    doc = mkdoc(blk(0, "for every x ≤ 3 we have y"))
    run(doc, cfg_on(tmp_path))
    assert len(diag(doc, "inline_math_no_proposal")) == 1
    # a record whose page field disagrees with its file name is not read either
    (d / "p0000.json").write_text(json.dumps({"page": 3, "elements": []}), encoding="utf-8")
    doc = mkdoc(blk(0, "for every x ≤ 3 we have y"))
    run(doc, cfg_on(tmp_path))
    assert len(diag(doc, "inline_math_no_proposal")) == 1


@pytest.mark.parametrize("field,value", [("model", "other"), ("revision", "f" * 16)])
def test_record_of_another_model_or_revision_is_missing(tmp_path, field, value):
    d = write_props(tmp_path, {0: [r"for every $x \le 3$ we have y"]})
    rec = json.loads((d / "p0000.json").read_text())
    rec[field] = value
    (d / "p0000.json").write_text(json.dumps(rec))
    doc = mkdoc(blk(0, "for every x ≤ 3 we have y"))
    run(doc, cfg_on(tmp_path))
    assert [x.page for x in diag(doc, "inline_math_no_proposal")] == [0]
    assert latex_anns(doc) == [] and doc.pipeline.inline_math is None


def test_manifest_without_revision_matches_only_records_without_one(tmp_path):
    man = {k: v for k, v in MANIFEST.items() if k != "revision"}
    write_props(tmp_path, {0: [r"for every $x \le 3$ we have y"]}, manifest=man)
    doc = mkdoc(blk(0, "for every x ≤ 3 we have y"))
    run(doc, cfg_on(tmp_path))
    assert [x.page for x in diag(doc, "inline_math_no_proposal")] == [0]
    assert latex_anns(doc) == []


@pytest.mark.parametrize("manifest", [
    None,
    {k: v for k, v in MANIFEST.items() if k != "license_url"},
    {**MANIFEST, "license_name": " "},
    {**MANIFEST, "model": "other"},
])
def test_missing_or_incomplete_manifest_accepts_nothing(tmp_path, manifest):
    write_props(tmp_path, {0: [r"for every $x \le 3$ we have y"]}, manifest=manifest)
    doc = mkdoc(blk(0, "for every x ≤ 3 we have y"))
    before = [b.model_dump() for b in doc.blocks]
    run(doc, cfg_on(tmp_path))
    (d,) = diag(doc, "inline_math_no_manifest")
    assert d.severity == "warn" and d.page is None
    assert [b.model_dump() for b in doc.blocks] == before
    assert doc.pipeline.inline_math is None and not diag(doc, "inline_math_overlay")


# ---------------------------------------------------------------- accepted overlays

def test_accepted_sets_latex_on_same_range_math_ann(tmp_path):
    write_props(tmp_path, {0: [r"for every $x \le 3$ we have y"]})
    math = InlineAnn(start=10, end=15, kind="math")
    b = blk(0, "for every x ≤ 3 we have y", anns=[InlineAnn(start=0, end=3, kind="bold"), math])
    doc = mkdoc(b)
    run(doc, cfg_on(tmp_path))
    assert [a.kind for a in b.anns] == ["bold", "math"]
    assert b.anns[1].latex == r"x \le 3" and b.anns[0].latex is None
    assert b.text == "for every x ≤ 3 we have y"
    info = doc.pipeline.inline_math
    assert info is not None and info.model == MODEL and info.n_latex == 1
    assert info.license_url == MANIFEST["license_url"] and info.revision == MANIFEST["revision"]
    s = overlay_summary(doc)
    assert s["items"] == 1 and s["accepted"] == 1


def test_accepted_adds_math_ann_when_none_has_the_range(tmp_path):
    write_props(tmp_path, {0: [r"for every $x \le 3$ we have y"]})
    b = blk(0, "for every x ≤ 3 we have y", anns=[InlineAnn(start=10, end=11, kind="math")])
    doc = mkdoc(b)
    run(doc, cfg_on(tmp_path))
    assert [(a.start, a.end, a.kind, a.latex) for a in b.anns] == \
        [(10, 11, "math", None), (10, 15, "math", r"x \le 3")]


def test_period_outside_the_range(tmp_path):
    write_props(tmp_path, {0: [r"the angle $\theta$. we have y here"]})
    b = blk(0, "the angle θ. we have y here")
    doc = mkdoc(b)
    run(doc, cfg_on(tmp_path))
    assert latex_anns(doc) == [(b.id, 10, 11, r"\theta")]



# ---------------------------------------------------------------- re-entry (PKG-132, review finding 4)

def _overlaid(tmp_path: Path) -> Document:
    """One range on an existing `math` annotation, one added by the stage, one bold."""
    write_props(tmp_path, {0: [r"for every $x \le 3$ we have y", r"so $\alpha$ holds here now"]})
    return mkdoc(blk(0, "for every x ≤ 3 we have y",
                     anns=[InlineAnn(start=0, end=3, kind="bold"),
                           InlineAnn(start=10, end=15, kind="math")]),
                 blk(1, "so α holds here now", order=1))


def test_first_run_on_the_re_entry_fixture(tmp_path):
    doc = _overlaid(tmp_path)
    run(doc, cfg_on(tmp_path))
    assert [(a.kind, a.start, a.end, a.latex) for a in doc.blocks[0].anns] == \
        [("bold", 0, 3, None), ("math", 10, 15, r"x \le 3")]
    assert [(a.kind, a.start, a.end, a.latex) for a in doc.blocks[1].anns] == \
        [("math", 3, 4, r"\alpha")]
    assert [d.code for d in doc.diagnostics] == ["inline_math_overlay"]
    assert not diag(doc, "inline_math_already_applied")


def _without_already_applied(doc: Document) -> str:
    js = json.loads(doc.model_dump_json())
    extra = [d for d in js["diagnostics"] if d["code"] == "inline_math_already_applied"]
    assert extra == [{"severity": "info", "code": "inline_math_already_applied",
                      "stage": "inline_math", "message": extra[0]["message"], "page": None,
                      "block_id": None}]
    js["diagnostics"] = [d for d in js["diagnostics"] if d not in extra]
    return json.dumps(js, sort_keys=True)


def test_second_run_on_an_overlaid_document_changes_only_one_diagnostic(tmp_path):
    doc = _overlaid(tmp_path)
    run(doc, cfg_on(tmp_path))
    first = json.dumps(json.loads(doc.model_dump_json()), sort_keys=True)
    run(doc, cfg_on(tmp_path))
    assert _without_already_applied(doc) == first
    # also after a JSON round trip, as `paperparse_ext.proposer.apply` reads stored documents
    again = Document.model_validate_json(first)
    run(again, cfg_on(tmp_path))
    assert _without_already_applied(again) == first


@pytest.mark.parametrize("marker", ["latex", "info"])
def test_either_marker_stops_re_entry(tmp_path, marker):
    doc = _overlaid(tmp_path)
    run(doc, cfg_on(tmp_path))
    if marker == "latex":
        doc.pipeline.inline_math = None
    else:
        for b in doc.blocks:
            for a in b.anns:
                a.latex = None
    before = json.dumps(json.loads(doc.model_dump_json()), sort_keys=True)
    run(doc, cfg_on(tmp_path))
    assert _without_already_applied(doc) == before


def test_key_off_leaves_an_overlaid_document_alone(tmp_path):
    doc = _overlaid(tmp_path)
    run(doc, cfg_on(tmp_path))
    first = doc.model_dump_json()
    run(doc, Config(inline_math={"source": "off"}))
    assert doc.model_dump_json() == first


# ---------------------------------------------------------------- reject classes

@pytest.mark.parametrize("ours,theirs,cls", [
    ("for every x ≤ 3 we have y", r"for evry $x \le 3$ we have y", "context"),
    ("for every we have y", r"for every $x$ we have y", "empty"),
    ("the map g(x we have y", r"the map $g(x)$ we have y", "brackets"),
    ("for every ( ) we have y", r"for every $()$ we have y", "unverifiable"),
    ("for every x we have y", r"for every $\hat{x$ we have y", "shape"),
    ("for every x ≤ 3 we have y", r"for every $x \le 4$ we have y", "skeleton"),
    ("for every x ≤ 3 we have y", r"for every $x < 3$ we have y", "ops"),
])
def test_reject_classes(tmp_path, ours, theirs, cls):
    write_props(tmp_path, {0: [theirs]})
    doc = mkdoc(blk(0, ours))
    run(doc, cfg_on(tmp_path))
    s = overlay_summary(doc)
    assert s["items"] == 1 and s["accepted"] == 0 and s[cls] == 1
    assert latex_anns(doc) == [] and doc.pipeline.inline_math is None


def test_cross_block(tmp_path):
    write_props(tmp_path, {0: [r"the value $x$ is fixed"]})
    doc = mkdoc(blk(0, "the value a b", order=0), blk(1, "c d is fixed", order=1))
    run(doc, cfg_on(tmp_path))
    assert overlay_summary(doc)["cross_block"] == 1


def test_overlap(tmp_path):
    # two adjacent items share their anchors, so both get the range "x y" and pass the guard
    write_props(tmp_path, {0: [r"for every $x y$ $x\,y$ we have z"]})
    doc = mkdoc(blk(0, "for every x y we have z"))
    run(doc, cfg_on(tmp_path))
    s = overlay_summary(doc)
    assert s["overlap"] == 2 and s["accepted"] == 0


def test_summary_lists_every_class(tmp_path):
    write_props(tmp_path, {0: [r"for every $x$ we have y"]})
    doc = mkdoc(blk(0, "for every x we have y"))
    run(doc, cfg_on(tmp_path))
    assert set(overlay_summary(doc)) == {"items", "accepted", *stage.REJECT_CLASSES}


@pytest.mark.parametrize("kind", ["cite", "link", "footnote_ref", "xref"])
@pytest.mark.parametrize("span,conflict", [
    ((9, 12), True),   # partly overlaps "x ≤ 3" (10, 15)
    ((12, 13), True),  # inside the range: the range contains it
    ((4, 24), False),  # the range lies inside it
    ((10, 15), False),  # same range: lies inside it
    ((16, 18), False),  # disjoint
])
def test_ann_conflict(tmp_path, kind, span, conflict):
    write_props(tmp_path, {0: [r"for every $x \le 3$ we have y"]})
    other = InlineAnn(start=span[0], end=span[1], kind=kind, target="t")
    b = blk(0, "for every x ≤ 3 we have y", anns=[other])
    doc = mkdoc(b)
    run(doc, cfg_on(tmp_path))
    s = overlay_summary(doc)
    assert s["ann_conflict"] == int(conflict) and s["accepted"] == int(not conflict)
    assert (latex_anns(doc) == []) is conflict
    assert (doc.pipeline.inline_math is None) is conflict


def test_context_tokens_is_k(tmp_path):
    # one anchor token before the item and the block does not start there
    write_props(tmp_path, {0: [r"so $x$ is positive"]})
    doc = mkdoc(blk(0, "and so x is positive"))
    run(doc, cfg_on(tmp_path, k=2))
    assert overlay_summary(doc)["context"] == 1
    doc = mkdoc(blk(0, "and so x is positive"))
    run(doc, cfg_on(tmp_path, k=1))
    assert overlay_summary(doc)["accepted"] == 1


def test_furniture_and_ineligible_blocks_untouched(tmp_path):
    write_props(tmp_path, {0: [r"for every $x$ we have y"]})
    doc = mkdoc(blk(0, "for every x we have y", role="page_header", order=None))
    run(doc, cfg_on(tmp_path))
    assert overlay_summary(doc)["context"] == 1 and latex_anns(doc) == []


# ---------------------------------------------------------------- Block.text identity

WORDS = ["the", "value", "of", "x", "is", "y", "θ", "=", "2", "α", "≤", "3", "we", "have",
         "f(x)", "(a)", "b,", "c.", "|0⟩", "∆t"]
LATEX = {"x": "x", "y": "y", "θ": r"\theta", "2": "2", "α": r"\alpha", "3": "3",
         "f(x)": "f(x)", "|0⟩": r"|0\rangle", "∆t": r"\Delta t"}


def _random_case(rng: random.Random) -> tuple[list[Block], list[str]]:
    blocks, props = [], []
    for i in range(rng.randint(1, 4)):
        ws = [rng.choice(WORDS) for _ in range(rng.randint(3, 14))]
        blocks.append(blk(i, " ".join(ws), order=i,
                          anns=[InlineAnn(start=0, end=len(ws[0]), kind="math")]))
        out = []
        for w in ws:
            r = rng.random()
            if w in LATEX and r < 0.5:
                out.append(f"${LATEX[w]}$")
            elif r < 0.6:
                out.append(f"${rng.choice(list(LATEX.values()))}$")
            elif r < 0.65:
                continue  # the model dropped a word
            else:
                out.append(w)
        props.append(" ".join(out))
    return blocks, props


@pytest.mark.parametrize("seed", range(40))
def test_block_text_identity_and_guard_property(tmp_path, seed):
    """Whatever the proposal says, only `anns` (latex) and `pipeline.inline_math` change;
    every block text is byte-identical and every latex passes the guard on its range."""
    rng = random.Random(seed)
    blocks, props = _random_case(rng)
    write_props(tmp_path, {0: props})
    doc = mkdoc(*blocks)
    before = doc.model_copy(deep=True)
    run(doc, cfg_on(tmp_path))
    for b0, b1 in zip(before.blocks, doc.blocks):
        assert b1.text == b0.text
        assert b1.model_dump(exclude={"anns"}) == b0.model_dump(exclude={"anns"})
        old = [a.model_dump(exclude={"latex"}) for a in b0.anns]
        assert [a.model_dump(exclude={"latex"}) for a in b1.anns][:len(old)] == old
        for a in b1.anns[len(old):]:
            assert a.kind == "math" and a.latex is not None
        for a in b1.anns:
            if a.latex is not None:
                assert guard(b1.text[a.start:a.end], a.latex)[0] == "accepted"
    d0 = before.model_dump(exclude={"blocks", "diagnostics", "pipeline"})
    assert doc.model_dump(exclude={"blocks", "diagnostics", "pipeline"}) == d0
    n = len(latex_anns(doc))
    assert (doc.pipeline.inline_math is None) == (n == 0)
    if n:
        assert doc.pipeline.inline_math.n_latex == n


# ---------------------------------------------------------------- whole pipeline

def test_pipeline_key_on_without_proposals_changes_only_diagnostics(synth_two_col, tmp_path):
    pdf, _ = synth_two_col
    off = parse(pdf, Config(use_llm=False, inline_math={"source": "off"}))
    on = parse(pdf, Config(use_llm=False, inline_math={
        "source": "proposal", "proposal_dir": str(tmp_path), "proposal_model": MODEL}))
    a = json.loads(off.model_dump_json())
    b = json.loads(on.model_dump_json())
    # PKG-127: exactly one document-level `inline_math_no_proposal`, no overlay summary
    extra = [d for d in b["diagnostics"] if d["code"].startswith("inline_math")]
    assert [(d["code"], d["page"]) for d in extra] == [("inline_math_no_proposal", None)]
    b["diagnostics"] = [d for d in b["diagnostics"] if d not in extra]
    a["pipeline"]["config_hash"] = b["pipeline"]["config_hash"] = "N"
    assert a == b
    assert "inline_math" not in b["pipeline"] and "inline_math" not in off.pipeline.stage_methods


def test_pipeline_key_on_with_a_proposal(synth_two_col, tmp_path):
    pdf, _ = synth_two_col
    base = parse(pdf, Config(use_llm=False))
    # a proposal that repeats one paragraph word for word, its first word as inline math
    b = next(x for x in base.blocks if x.page == 0 and x.role == "paragraph"
             and len(x.text.split()) > 6)
    ws = b.text.split(" ")
    i = next(k for k, w in enumerate(ws) if k >= 2 and w.isalpha() and k < len(ws) - 3)
    prop = " ".join(ws[:i] + [f"${ws[i]}$"] + ws[i + 1:])
    root = tmp_path / "props"
    d = root / base.source.sha256 / MODEL
    d.mkdir(parents=True)
    (d / "p0000.json").write_text(json.dumps({"model": MODEL, "revision": MANIFEST["revision"], "page": 0,
                                              "elements": [{"cat": "text", "text": prop}]}))
    (d / "manifest.json").write_text(json.dumps(MANIFEST))
    on = parse(pdf, Config(use_llm=False, inline_math={
        "source": "proposal", "proposal_dir": str(root), "proposal_model": MODEL}))
    got = [(x.id, a.start, a.end, a.latex) for x in on.blocks for a in x.anns if a.latex]
    start = len(" ".join(ws[:i])) + 1
    assert got == [(b.id, start, start + len(ws[i]), ws[i])]
    assert on.pipeline.inline_math is not None and on.pipeline.inline_math.n_latex == 1
    js = json.loads(on.model_dump_json())
    assert js["pipeline"]["inline_math"]["model"] == MODEL
    assert not [x for x in on.diagnostics if x.severity == "error"]
    assert [x.text for x in on.blocks] == [x.text for x in base.blocks]


# ---------------------------------------------------------------- amendment 10b (strict rules)

def test_reviewer_reproduction_nothing_accepted(tmp_path):
    """Reviewer blocker 1: text `x`, proposal `$x\\text{ привет мир ١٢}$` -> not accepted
    (charset), counted in the diagnostic, Markdown unchanged."""
    from paperparse.render_md import render_markdown
    write_props(tmp_path, {0: [r"for every $x\text{ привет мир ١٢}$ we have y"]})
    doc = mkdoc(blk(0, "for every x we have y"))
    md0 = render_markdown(doc)
    run(doc, cfg_on(tmp_path))
    s = overlay_summary(doc)
    assert s["items"] == 1 and s["accepted"] == 0 and s["charset"] == 1
    assert latex_anns(doc) == [] and doc.pipeline.inline_math is None
    doc.diagnostics = []
    assert render_markdown(doc) == md0


@pytest.mark.parametrize("theirs,cls", [
    (r"for every $x\hbar$ we have y", "command"),
    (r"for every $x 2$ we have y", "skeleton"),
])
def test_strict_classes_counted_by_the_stage(tmp_path, theirs, cls):
    write_props(tmp_path, {0: [theirs]})
    doc = mkdoc(blk(0, "for every x we have y"))
    run(doc, cfg_on(tmp_path))
    assert overlay_summary(doc)[cls] == 1 and latex_anns(doc) == []


def test_number_and_order_classes_counted_by_the_stage(tmp_path):
    write_props(tmp_path, {0: [r"we take $p = 0.50$ here and $y<x$ now"]})
    doc = mkdoc(blk(0, "we take p = 0.05 here and x<y now"))
    run(doc, cfg_on(tmp_path))
    s = overlay_summary(doc)
    assert s["number"] == 1 and s["order"] == 1 and s["accepted"] == 0
