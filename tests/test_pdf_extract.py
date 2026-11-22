"""Tests for paperparse.pdf (atoms, NativeTextLayer, extract) — package 04."""

from __future__ import annotations

import hashlib
import io
import time
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from fixtures.synth import TWO_COL_ZONES
from paperparse.pdf.atoms import DocAtoms, PageAtoms
from paperparse.pdf.extract import extract
from paperparse.pdf.textlayer import NativeTextLayer, TextLayerProvider, classify_text_layer

# Observed with an independent get_links() loop over papers/attention.pdf (the package
# expected 17 URI links; the PDF has 18: tensor2tensor is linked twice).
ATT_URI_LINKS = 18
ATT_INTERNAL_LINKS = 95


@pytest.fixture(scope="module")
def att() -> DocAtoms:
    path = Path(__file__).resolve().parent.parent / "papers" / "attention.pdf"
    if not path.exists():
        pytest.skip("papers/attention.pdf is missing")
    return extract(path)


@pytest.fixture(scope="module")
def two(synth_two_col) -> tuple[DocAtoms, object]:
    path, spec = synth_two_col
    return extract(path), spec


@pytest.fixture(scope="module")
def single(synth_single) -> tuple[DocAtoms, object]:
    path, spec = synth_single
    return extract(path), spec


def page_text(p: PageAtoms) -> str:
    return "\n".join(ln.text for ln in p.lines)


# --------------------------------------------------------------------------
# attention.pdf
# --------------------------------------------------------------------------
@pytest.mark.needs_paper
def test_attention_pages_and_text(att: DocAtoms) -> None:
    assert len(att.pages) == 15
    assert all(p.text_layer == "native" for p in att.pages)
    t0 = page_text(att.pages[0])
    for s in ("lukaszkaiser@google.com", "nikip@google.com", "∗", "†", "‡", "Łukasz"):
        assert s in t0, s


@pytest.mark.needs_paper
def test_attention_independent_link_count(attention_pdf: Path) -> None:
    with pymupdf.open(attention_pdf) as doc:
        kinds = [lk["kind"] for page in doc for lk in page.get_links()]
    assert kinds.count(pymupdf.LINK_URI) == ATT_URI_LINKS
    assert sum(k in (pymupdf.LINK_GOTO, pymupdf.LINK_NAMED) for k in kinds) == ATT_INTERNAL_LINKS


@pytest.mark.needs_paper
def test_attention_links_and_toc(att: DocAtoms) -> None:
    links = [lk for p in att.pages for lk in p.links]
    uris = [lk for lk in links if lk.kind == "uri"]
    assert len(uris) == ATT_URI_LINKS
    assert any("github.com/tensorflow/tensor2tensor" in (lk.uri or "") for lk in uris)
    internal = [lk for lk in links if lk.kind in ("goto", "named")]
    assert len(internal) == ATT_INTERNAL_LINKS
    resolved = [lk for lk in internal if lk.dest_page is not None and lk.dest_point is not None]
    assert len(resolved) >= 0.8 * len(internal)
    assert att.toc and any("Model Architecture" in t for _, t, _ in att.toc)
    assert all(-1 <= pg < len(att.pages) for _, _, pg in att.toc)


@pytest.mark.needs_paper
def test_attention_named_dest_is_top_left(att: DocAtoms) -> None:
    """A citation link must land on (just above) the bibliography entry it targets."""
    ok = 0
    for lk in (lk for p in att.pages for lk in p.links if lk.kind == "named"):
        if lk.dest_name == "cite.hochreiter1997":
            target = att.pages[lk.dest_page]
            entry = next(ln for ln in target.lines if ln.text.startswith("[13]"))
            assert abs(lk.dest_point[1] - entry.bbox[1]) < 15
            ok += 1
    assert ok >= 1


@pytest.mark.needs_paper
def test_attention_figures_and_tables(att: DocAtoms) -> None:
    fig = next(p for p in att.pages if "Figure 1:" in page_text(p))
    assert fig.images or any(not c.is_rule_only for c in fig.drawings)
    tab = next(p for p in att.pages if "Table 2:" in page_text(p))
    assert sum(r.horizontal for r in tab.rules) >= 2
    # vector figures at the end of the paper are big non-rule clusters
    assert any(c.n_paths >= 600 and not c.is_rule_only for c in att.pages[13].drawings)


@pytest.mark.needs_paper
def test_attention_meta_and_speed(attention_pdf: Path) -> None:
    t = time.perf_counter()
    doc = extract(attention_pdf)
    assert time.perf_counter() - t < 5.0
    assert doc.sha256 == hashlib.sha256(attention_pdf.read_bytes()).hexdigest()
    assert isinstance(doc.pdf_metadata, dict) and "format" in doc.pdf_metadata
    assert doc.path == str(attention_pdf)


# --------------------------------------------------------------------------
# Invariants on all three test PDFs
# --------------------------------------------------------------------------
def _in_page(b, p: PageAtoms, tol: float = 2.0) -> bool:
    return (b[0] >= -tol and b[1] >= -tol and b[2] <= p.width + tol and b[3] <= p.height + tol)


@pytest.mark.parametrize("which", ["two", "single", "att"])
def test_invariants(which: str, request) -> None:
    if which == "att":
        path = Path(__file__).resolve().parent.parent / "papers" / "attention.pdf"
        if not path.exists():
            pytest.skip("papers/attention.pdf is missing")
        doc = request.getfixturevalue("att")
    else:
        doc = request.getfixturevalue(which)[0]
    line_ids: set[str] = set()
    word_ids: set[str] = set()
    for p in doc.pages:
        assert p.lines
        for ln in p.lines:
            assert ln.text == "".join(s.text for s in ln.spans)
            assert ln.text.strip()
            assert ln.page == p.index and ln.id.startswith(f"p{p.index:03d}-l")
            assert _in_page(ln.bbox, p), (ln.id, ln.bbox)
            for s in ln.spans:
                assert s.text == "".join(ch.c for ch in s.chars)
                assert _in_page(s.bbox, p)
                assert all(_in_page(ch.bbox, p) for ch in s.chars)
            line_ids.add(ln.id)
        for w in p.words:
            ln = doc.line(w.line_id)
            assert w.text == ln.text[w.char_start:w.char_end]
            assert w.text and not any(c.isspace() for c in w.text)
            assert _in_page(w.bbox, p)
            word_ids.add(w.id)
        for b in ([lk.bbox for lk in p.links] + [i.bbox for i in p.images]
                  + [c.bbox for c in p.drawings] + [(r.x0, r.y0, r.x1, r.y1) for r in p.rules]):
            assert _in_page(b, p), b
    assert len(line_ids) == sum(len(p.lines) for p in doc.pages)
    assert len(word_ids) == sum(len(p.words) for p in doc.pages)


def test_words_cover_line_text(two) -> None:
    doc, _ = two
    for p in doc.pages:
        by_line: dict[str, list[str]] = {}
        for w in p.words:
            by_line.setdefault(w.line_id, []).append(w.text)
        for ln in p.lines:
            assert by_line.get(ln.id, []) == ln.text.split()


# --------------------------------------------------------------------------
# Synthetic two-column document
# --------------------------------------------------------------------------
def test_synth_superscripts(two) -> None:
    doc, _ = two
    p0 = doc.pages[0]
    inline = next(ln for ln in p0.lines if "baseline1 keeps" in ln.text)
    marker = next(s for s in inline.spans if s.text == "1")
    assert marker.superscript and not marker.subscript
    assert not any(s.superscript for s in inline.spans if s is not marker)
    fn = next(ln for ln in p0.lines if "first footnote text" in ln.text)
    assert fn.text.startswith("1")
    assert fn.spans[0].text == "1" and fn.spans[0].superscript
    assert not fn.spans[-1].superscript


def test_synth_columns_stay_separate(two) -> None:
    doc, _ = two
    gutter = (297.0, 315.0)
    for p in doc.pages:
        for ln in p.lines:
            cy = (ln.bbox[1] + ln.bbox[3]) / 2
            if not any(z0 <= cy <= z1 for z0, z1 in TWO_COL_ZONES[p.index]):
                continue  # full-width zones (header, title, abstract, figure, page number)
            assert not (ln.bbox[0] < gutter[0] and ln.bbox[2] > gutter[1]), ln.text
    p0 = doc.pages[0]
    left = [ln for ln in p0.lines if ln.bbox[2] <= gutter[0] + 1 and 200 < ln.baseline_y < 720]
    right = [ln for ln in p0.lines if ln.bbox[0] >= gutter[1] - 1 and 200 < ln.baseline_y < 720]
    same = [(a, b) for a in left for b in right
            if abs(a.spans[-1].origin[1] - b.spans[-1].origin[1]) < 0.5]
    assert len(same) >= 2  # column heading row and the footnote row
    assert all(a.id != b.id for a, b in same)


def test_synth_links(two) -> None:
    doc, spec = two
    links = [lk for p in doc.pages for lk in p.links]
    uris = [lk for lk in links if lk.kind == "uri"]
    assert [lk.uri for lk in uris] == spec.uri_links
    assert uris[0].page == 1
    gotos = [lk for lk in links if lk.kind == "goto"]
    assert len(gotos) == 2
    p1 = doc.pages[1]
    for lk, label in zip(gotos, ("[1]", "[2]")):
        assert lk.page == 0 and lk.dest_page == 1 and lk.dest_point is not None
        entry = next(ln for ln in p1.lines if ln.text.startswith(label))
        assert abs(lk.dest_point[1] - entry.bbox[1]) <= 15, (label, lk.dest_point, entry.bbox)
        # the source rectangle covers the citation marker
        assert any(w.text.startswith(label) for w in doc.pages[0].words_in(lk.bbox))


def test_synth_image_and_rules(two) -> None:
    doc, spec = two
    p1 = doc.pages[spec.figure_page]
    assert len(p1.images) == 1
    img = p1.images[0]
    assert all(abs(a - b) <= 2 for a, b in zip(img.bbox, spec.figure_bbox))
    assert (img.width, img.height) == (300, 120)
    tb = spec.table_bbox
    table_rules = [r for r in p1.rules if r.horizontal and abs(r.x0 - tb[0]) < 1
                   and abs(r.x1 - tb[2]) < 1]
    assert sorted(round(r.y0) for r in table_rules) == [424, 442, 486]
    assert all(r.y0 == r.y1 and 0 < r.width < 2 for r in table_rules)
    # footnote rule on page 0 (40 pt long, 0.5 pt wide)
    assert any(r.horizontal and abs((r.x1 - r.x0) - 40) < 1 for r in doc.pages[0].rules)


def test_synth_toc_meta(two) -> None:
    doc, _ = two
    assert doc.toc == [(1, "Introduction", 0), (1, "Method", 0), (1, "Results", 1),
                       (1, "References", 1)]
    assert doc.pdf_metadata["producer"] == "paperparse-synth"


def test_helpers(two) -> None:
    doc, _ = two
    p0 = doc.pages[0]
    first = p0.lines[0]
    assert doc.line(first.id) is first
    with pytest.raises(KeyError):
        doc.line("p099-l0000")
    assert first in p0.lines_in(first.bbox)
    ws = p0.words_in(first.bbox)
    assert ws and all(w.line_id == first.id for w in ws)
    assert p0.words_in((0, 0, 1, 1)) == [] and p0.lines_in((0, 0, 1, 1)) == []
    assert [ln.id for ln in p0.lines] == [f"p000-l{i:04d}" for i in range(len(p0.lines))]


def test_single_column(single) -> None:
    doc, spec = single
    assert len(doc.pages) == 1 and doc.pages[0].text_layer == "native"
    text = page_text(doc.pages[0])
    assert spec.title in text
    fn = next(ln for ln in doc.pages[0].lines if spec.footnotes[0]["text"] in ln.text)
    assert fn.spans[0].superscript


# --------------------------------------------------------------------------
# Hand-built PDFs
# --------------------------------------------------------------------------
def _png(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 120, 120)).save(buf, format="PNG")
    return buf.getvalue()


def test_scanned_page_is_none(tmp_path: Path) -> None:
    doc = pymupdf.open()
    p = doc.new_page(width=612, height=792)
    p.insert_image(p.rect, stream=_png(200, 260))
    doc.new_page(width=612, height=792).insert_text((72, 72), "A normal text page " * 3)
    path = tmp_path / "scan.pdf"
    doc.save(path)
    atoms = extract(path)
    assert atoms.pages[0].text_layer == "none"
    assert atoms.pages[0].lines == [] and len(atoms.pages[0].images) == 1
    assert atoms.pages[1].text_layer == "native"


def test_classify_suspect() -> None:
    page = (0.0, 0.0, 100.0, 100.0)
    assert classify_text_layer("abc (cid:12) def" * 3, 1e4, [], page) == "suspect"
    assert classify_text_layer("ab�" * 10, 1e4, [], page) == "suspect"
    assert classify_text_layer("ab" + "x" * 100, 1e4, [], page) == "native"
    assert classify_text_layer("short", 1e4, [page], page) == "none"
    assert classify_text_layer("x" * 25, 1e4, [page], page) == "native"


def test_fragment_merge_inserts_one_space(tmp_path: Path) -> None:
    """Two fragments 0.2 x size apart on one baseline become one Line with one space.

    The right fragment is drawn first so MuPDF emits two separate lines (it would
    otherwise join them itself)."""
    size = 12.0
    w = pymupdf.Font("helv").text_length("Hello", fontsize=size)
    doc = pymupdf.open()
    p = doc.new_page(width=300, height=200)
    p.insert_text((50 + w + 0.2 * size, 100), "World", fontname="helv", fontsize=size)
    p.insert_text((50, 100), "Hello", fontname="helv", fontsize=size)
    # a far-away fragment on the same baseline must stay separate
    p.insert_text((200, 100), "Cell", fontname="helv", fontsize=size)
    path = tmp_path / "frag.pdf"
    doc.save(path)
    with pymupdf.open(path) as d:
        raw_lines = [ln for b in d[0].get_text("rawdict")["blocks"] for ln in b["lines"]]
    assert len(raw_lines) >= 2  # really separate fragments at the PyMuPDF level
    page = extract(path).pages[0]
    texts = [ln.text for ln in page.lines]
    assert "Hello World" in texts and "Cell" in texts
    merged = next(ln for ln in page.lines if ln.text == "Hello World")
    assert merged.text.count(" ") == 1
    space = next(s for s in merged.spans if s.text == " ")
    assert space.font == merged.spans[0].font and len(space.chars) == 1
    assert [w.text for w in page.words if w.line_id == merged.id] == ["Hello", "World"]


def test_custom_provider(synth_single) -> None:
    path, _ = synth_single

    class Counting:
        name = "counting"

        def __init__(self) -> None:
            self.calls = 0

        def pages(self, pdf_path):
            self.calls += 1
            return NativeTextLayer().pages(pdf_path)

    prov = Counting()
    assert isinstance(prov, TextLayerProvider)
    assert isinstance(NativeTextLayer(), TextLayerProvider)
    doc = extract(path, provider=prov)
    assert prov.calls == 1 and len(doc.pages) == 1 and doc.pages[0].lines


def test_named_destinations(tmp_path: Path) -> None:
    """Named dests resolve to top-left points; y-only dests get x=0; missing ones -> None."""
    doc = pymupdf.open()
    doc.new_page(width=612, height=792)
    doc.new_page(width=612, height=792)
    p0, p1 = doc[0], doc[1]
    p0.insert_text((72, 72), "Links to the second page are drawn on this page.")
    p1.insert_text((72, 300), "Target text on the second page of this document.")
    dests = doc.get_new_xref()
    doc.update_object(dests, f"<< /xyz [{p1.xref} 0 R /XYZ 72 600 0] "
                             f"/fhy [{p1.xref} 0 R /XYZ null 500 null] "
                             f"/fit [{p1.xref} 0 R /Fit] >>")
    doc.xref_set_key(doc.pdf_catalog(), "Dests", f"{dests} 0 R")
    names = ["xyz", "fhy", "fit", "missing"]
    for i, n in enumerate(names):
        p0.insert_link({"kind": pymupdf.LINK_NAMED, "nameddest": n,
                        "from": pymupdf.Rect(72, 100 + 20 * i, 200, 115 + 20 * i)})
    path = tmp_path / "named.pdf"
    doc.save(path)
    links = {lk.dest_name: lk for lk in extract(path).pages[0].links}
    assert set(links) == set(names) and all(lk.kind == "named" for lk in links.values())
    assert links["xyz"].dest_page == 1 and links["xyz"].dest_point == pytest.approx((72, 192))
    assert links["fhy"].dest_page == 1 and links["fhy"].dest_point == pytest.approx((0, 292))
    assert links["fit"].dest_page == 1 and links["fit"].dest_point is None
    assert links["missing"].dest_page is None and links["missing"].dest_point is None


# ==========================================================================
# Package 41: one coordinate space on rotated pages, valid boxes, streaming hash
# ==========================================================================
import math  # noqa: E402

import numpy as np  # noqa: E402

from paperparse.pdf.atoms import Line, Span, Word  # noqa: E402
from paperparse.pdf.render import render_page  # noqa: E402

ROT_W, ROT_H = 400.0, 600.0     # unrotated page size
FS = 14.0                       # font size of the test words
WORDS = ("I", "Wide", "Mmmmmmmm")
LINE_AT = (60.0, 100.0)         # displayed baseline start of the word line
TARGET_AT = (80.0, 250.0)       # displayed baseline start of "Target" on page 1
FILL_RECT = (60.0, 160.0, 160.0, 220.0)
IMAGE_RECT = (200.0, 300.0, 300.0, 350.0)
RULE = ((60.0, 400.0), (300.0, 400.0))
BLUE, GREEN = (0, 0, 255), (0, 160, 0)


def _word_box(x: float, baseline: float, text: str) -> tuple[float, float, float, float]:
    """Approximate displayed bbox of `text` set upright in helv at FS (for link rects)."""
    w = pymupdf.get_text_length(text, fontname="helv", fontsize=FS)
    return (x, baseline - 1.075 * FS, x + w, baseline + 0.3 * FS)


def _word_x(i: int) -> float:
    prefix = " ".join(WORDS[:i]) + (" " if i else "")
    return LINE_AT[0] + pymupdf.get_text_length(prefix, fontname="helv", fontsize=FS)


def _make_rotated(path: Path, rot: int, rot_dest: int, upright: bool) -> None:
    """Page 0: three words, a filled rect, an image, a rule, a URI and a GOTO link;
    page 1: the word "Target". Built unrotated, then `set_rotation`.

    upright=True: geometry is given in displayed coordinates and mapped back to the
    unrotated space, text set with ``rotate=rot``, so the displayed page reads left to
    right with a horizontal rule. upright=False: same unrotated drawing for every `rot`
    (text appears sideways / upside down on rotated pages)."""
    doc = pymupdf.open()
    doc.new_page(width=ROT_W, height=ROT_H)
    doc.new_page(width=ROT_W, height=ROT_H)

    def derot(pno: int, r: int) -> pymupdf.Matrix:
        pg = doc[pno]
        pg.set_rotation(r)
        m = pg.derotation_matrix
        pg.set_rotation(0)
        return m

    m0 = derot(0, rot) if upright else pymupdf.Matrix(1, 0, 0, 1, 0, 0)
    m1 = derot(1, rot_dest) if upright else pymupdf.Matrix(1, 0, 0, 1, 0, 0)
    trot = rot if upright else 0
    trot1 = rot_dest if upright else 0

    def pt(m, x, y):
        return pymupdf.Point(x, y) * m

    def rect(m, b):
        return pymupdf.Rect(b) * m

    p1 = doc[1]
    p1.insert_text(pt(m1, *TARGET_AT), "Target", fontsize=FS, fontname="helv", rotate=trot1)
    p0 = doc[0]
    p0.insert_text(pt(m0, *LINE_AT), " ".join(WORDS), fontsize=FS, fontname="helv",
                   rotate=trot)
    p0.draw_rect(rect(m0, FILL_RECT), fill=(1, 0.6, 0.6), color=None)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 8, 8), False)
    pix.set_rect(pix.irect, BLUE)
    p0.insert_image(rect(m0, IMAGE_RECT), pixmap=pix, keep_proportion=False)
    p0.draw_line(pt(m0, *RULE[0]), pt(m0, *RULE[1]), color=tuple(c / 255 for c in GREEN),
                 width=1.5)
    uri_box = pymupdf.Rect(_word_box(_word_x(1), LINE_AT[1], WORDS[1])) + (-2, -2, 2, 2)
    goto_box = pymupdf.Rect(_word_box(_word_x(2), LINE_AT[1], WORDS[2])) + (-2, -2, 2, 2)
    tgt_top = (TARGET_AT[0], TARGET_AT[1] - 1.075 * FS)  # displayed top-left of "Target"
    p0.insert_link({"kind": pymupdf.LINK_URI, "uri": "https://example.org/x",
                    "from": rect(m0, uri_box)})
    p0.insert_link({"kind": pymupdf.LINK_GOTO, "page": 1, "from": rect(m0, goto_box),
                    "to": pt(m1, *tgt_top)})
    doc[0].set_rotation(rot)
    doc[1].set_rotation(rot_dest)
    doc.save(path)
    doc.close()


def _pixels(path: Path, page: int) -> np.ndarray:
    png, (w, h), dpi = render_page(path, page, 72)
    assert dpi == 72
    with Image.open(io.BytesIO(png)) as im:
        arr = np.asarray(im.convert("RGB")).astype(int)
    assert arr.shape[:2] == (h, w)
    return arr


def _mask_box(mask: np.ndarray) -> tuple[float, float, float, float]:
    ys, xs = np.nonzero(mask)
    assert len(xs), "colour not found in the rendered page"
    return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _in_box(xs, ys, b, pad: float) -> np.ndarray:
    return (xs >= b[0] - pad) & (xs <= b[2] + pad) & (ys >= b[1] - pad) & (ys <= b[3] + pad)


def _alignment(atoms: DocAtoms, pa: PageAtoms, arr: np.ndarray) -> tuple[float, float]:
    """(min over words of the 95%-check ratio, share of dark pixels inside word boxes)."""
    dark = (arr < 128).all(axis=2)
    ys, xs = np.nonzero(dark)
    cx, cy = xs + 0.5, ys + 0.5  # pixel centres, 1 px = 1 pt at 72 dpi
    worst = 1.0
    for w in pa.words:
        near = _in_box(cx, cy, w.bbox, 2.0)
        assert near.sum() > 10, f"no ink near word {w.text!r} at {w.bbox}"
        inside = near & _in_box(cx, cy, w.bbox, 1.0)
        worst = min(worst, inside.sum() / near.sum())
        # along the reading axis, the word's ink spans most of its box (catches
        # swapped word boxes)
        d = atoms.line(w.line_id).dir
        long_axis = 0 if abs(d[0]) >= abs(d[1]) else 1
        ink = (cx if long_axis == 0 else cy)[inside]
        span = w.bbox[2 + long_axis] - w.bbox[long_axis]
        assert ink.max() - ink.min() >= 0.7 * span - 2, w.text
    covered = np.zeros(len(xs), dtype=bool)
    for w in pa.words:
        covered |= _in_box(cx, cy, w.bbox, 0.0)
    return worst, float(covered.mean())


def _all_boxes(pa: PageAtoms):
    for ln in pa.lines:
        yield ln.bbox
        for sp in ln.spans:
            yield sp.bbox
            for ch in sp.chars:
                yield ch.bbox
    for w in pa.words:
        yield w.bbox
    for x in (*pa.links, *pa.images, *pa.drawings):
        yield x.bbox
    for r in pa.rules:
        yield (r.x0, r.y0, r.x1, r.y1)


def _contains(outer, inner, tol: float) -> bool:
    return (outer[0] - tol <= inner[0] and outer[1] - tol <= inner[1]
            and inner[2] <= outer[2] + tol and inner[3] <= outer[3] + tol)


ROT_ALIGN: dict[tuple[int, bool], tuple[float, float]] = {}  # (rot, upright) -> numbers


@pytest.mark.parametrize("upright", [True, False], ids=["upright", "plain"])
@pytest.mark.parametrize("rot", [0, 90, 180, 270])
def test_rotated_page_one_space(tmp_path: Path, rot: int, upright: bool) -> None:
    path = tmp_path / f"rot{rot}.pdf"
    _make_rotated(path, rot, rot, upright)
    atoms = extract(path)
    pa = atoms.pages[0]
    swap = rot in (90, 270)
    assert (pa.width, pa.height) == ((ROT_H, ROT_W) if swap else (ROT_W, ROT_H))
    assert pa.rotation == rot and pa.dropped_atoms == 0
    arr = _pixels(path, 0)
    assert arr.shape[:2] == (round(pa.height), round(pa.width))

    # words <-> dark pixels
    assert [w.text for w in pa.words] == list(WORDS)
    worst, covered = _alignment(atoms, pa, arr)
    ROT_ALIGN[(rot, upright)] = (worst, covered)
    assert worst >= 0.95, (rot, worst)
    assert covered >= 0.90, (rot, covered)

    # image atom <-> blue pixels
    blue = (arr[..., 2] > 200) & (arr[..., 0] < 60) & (arr[..., 1] < 60)
    assert len(pa.images) == 1
    assert _iou(pa.images[0].bbox, _mask_box(blue)) >= 0.9

    # rule: horizontal iff horizontal in the image
    green = (arr[..., 1] > 100) & (arr[..., 0] < 60) & (arr[..., 2] < 60)
    gb = _mask_box(green)
    shown_horizontal = (gb[2] - gb[0]) > (gb[3] - gb[1])
    assert len(pa.rules) == 1 and pa.rules[0].horizontal == shown_horizontal
    rl = pa.rules[0]
    assert _contains(gb, (rl.x0, rl.y0, rl.x1, rl.y1), 1.0)
    if upright:
        assert shown_horizontal

    # filled rectangle: one drawing cluster on the pink pixels
    pink = (arr[..., 0] > 230) & (np.abs(arr[..., 1] - 153) < 20) & (np.abs(arr[..., 2] - 153) < 20)
    assert any(_iou(c.bbox, _mask_box(pink)) >= 0.9 for c in pa.drawings)

    # every box inside the page, ordered
    for b in _all_boxes(pa):
        assert b[0] <= b[2] and b[1] <= b[3]
        assert _contains((0, 0, pa.width, pa.height), b, 2.0), b

    # Line.dir: (1, 0) iff the words read left to right in the image
    line = atoms.line(pa.words[0].line_id)
    assert all(w.line_id == line.id for w in pa.words)
    c0 = [(w.bbox[0] + w.bbox[2]) / 2 for w in pa.words]
    c1 = [(w.bbox[1] + w.bbox[3]) / 2 for w in pa.words]
    reads = (np.sign(round(c0[-1] - c0[0])), np.sign(round(c1[-1] - c1[0])))
    assert line.dir == pytest.approx(reads, abs=1e-6)
    assert (line.dir == (1.0, 0.0)) == (upright or rot == 0)

    # links
    uri = next(lk for lk in pa.links if lk.kind == "uri")
    assert uri.uri == "https://example.org/x"
    assert _contains(uri.bbox, pa.words[1].bbox, 0.5)
    goto = next(lk for lk in pa.links if lk.kind == "goto")
    assert _contains(goto.bbox, pa.words[2].bbox, 0.5)
    assert goto.dest_page == 1 and goto.dest_point is not None
    tgt = next(w for w in atoms.pages[1].words if w.text == "Target")
    _check_dest(goto.dest_point, tgt.bbox, upright)


def _check_dest(dp, tb, upright: bool) -> None:
    if upright:  # displayed top-left of the word
        assert abs(dp[1] - tb[1]) <= 15 and tb[0] - 15 <= dp[0] <= tb[2] + 15, (dp, tb)
    else:  # the point is next to the (sideways) word
        dx = max(tb[0] - dp[0], 0.0, dp[0] - tb[2])
        dy = max(tb[1] - dp[1], 0.0, dp[1] - tb[3])
        assert math.hypot(dx, dy) <= 15, (dp, tb)


@pytest.mark.parametrize("rot,rot_dest", [(90, 0), (0, 270), (180, 90), (270, 180)])
def test_goto_dest_uses_destination_rotation(tmp_path: Path, rot: int, rot_dest: int) -> None:
    path = tmp_path / "dest.pdf"
    _make_rotated(path, rot, rot_dest, upright=True)
    atoms = extract(path)
    goto = next(lk for lk in atoms.pages[0].links if lk.kind == "goto")
    p1 = atoms.pages[1]
    assert p1.rotation == rot_dest
    tgt = next(w for w in p1.words if w.text == "Target")
    assert atoms.line(tgt.line_id).dir == (1.0, 0.0)
    _check_dest(goto.dest_point, tgt.bbox, upright=True)
    # the target word is where the destination page's pixels are
    worst, covered = _alignment(atoms, p1, _pixels(path, 1))
    assert worst >= 0.95 and covered >= 0.90


@pytest.mark.parametrize("rot_dest", [0, 90, 180, 270])
def test_named_dest_on_rotated_page(tmp_path: Path, rot_dest: int, monkeypatch) -> None:
    """resolve_link and the raw-PDF-space fallback agree on a rotated destination page."""
    doc = pymupdf.open()
    doc.new_page(width=ROT_W, height=ROT_H)
    doc.new_page(width=ROT_W, height=ROT_H)
    p1 = doc[1]
    dests = doc.get_new_xref()
    doc.update_object(dests, f"<< /tgt [{p1.xref} 0 R /XYZ 72 500 0] >>")  # PDF space
    doc.xref_set_key(doc.pdf_catalog(), "Dests", f"{dests} 0 R")
    doc[0].insert_link({"kind": pymupdf.LINK_NAMED, "nameddest": "tgt",
                        "from": pymupdf.Rect(72, 100, 200, 115)})
    doc[1].set_rotation(rot_dest)
    path = tmp_path / "named_rot.pdf"
    doc.save(path)
    doc.close()
    # unrotated top-left (72, 100) -> rotated space of page 1
    with pymupdf.open(path) as d:
        want = tuple(pymupdf.Point(72, ROT_H - 500) * d[1].rotation_matrix)
    lk = extract(path).pages[0].links[0]
    assert lk.kind == "named" and lk.dest_page == 1
    assert lk.dest_point == pytest.approx(want)

    def boom(self, *a, **k):
        raise RuntimeError("no resolver")

    monkeypatch.setattr(pymupdf.Document, "resolve_link", boom)
    lk = extract(path).pages[0].links[0]
    assert lk.dest_page == 1 and lk.dest_point == pytest.approx(want)


def test_rotated_text_layer_classification_uses_rotated_images(tmp_path: Path) -> None:
    """A full-page scan on a rotated page is still `none` (image boxes are rotated too)."""
    doc = pymupdf.open()
    doc.new_page(width=300, height=500)
    pg = doc[0]
    pg.insert_image(pymupdf.Rect(0, 0, 300, 500), stream=_png(30, 50), keep_proportion=False)
    pg.set_rotation(90)
    path = tmp_path / "scan_rot.pdf"
    doc.save(path)
    doc.close()
    pa = extract(path).pages[0]
    assert pa.text_layer == "none"
    assert pa.images and _contains((0, 0, pa.width, pa.height), pa.images[0].bbox, 0.5)
    assert pa.images[0].bbox == pytest.approx((0, 0, 500, 300))


# ---------------------------------------------------------------- valid boxes

class _Stub:
    """Provider returning native atoms with injected defects."""

    name = "stub"

    def __init__(self, mutate) -> None:
        self.mutate = mutate

    def pages(self, pdf_path):
        pages = NativeTextLayer().pages(pdf_path)
        self.mutate(pages)
        return pages


def test_nan_line_dropped(synth_single) -> None:
    path, _ = synth_single
    ref = extract(path).pages[0]
    victim = ref.lines[1]
    n_words = sum(1 for w in ref.words if w.line_id == victim.id)
    assert n_words > 0

    def mutate(pages):
        ln = pages[0].lines[1]
        ln.bbox = (ln.bbox[0], math.nan, ln.bbox[2], ln.bbox[3])

    pa = extract(path, provider=_Stub(mutate)).pages[0]
    assert victim.id not in {ln.id for ln in pa.lines}
    assert victim.id not in {w.line_id for w in pa.words}
    assert len(pa.lines) == len(ref.lines) - 1
    assert len(pa.words) == len(ref.words) - n_words
    assert pa.dropped_atoms == 1 + n_words


@pytest.mark.parametrize("where", ["char", "span_origin", "dir", "baseline"])
def test_nonfinite_inside_line_drops_line(synth_single, where: str) -> None:
    path, _ = synth_single

    def mutate(pages):
        ln = pages[0].lines[0]
        sp = ln.spans[0]
        if where == "char":
            sp.chars[0].bbox = (math.inf, 0.0, 1.0, 1.0)
        elif where == "span_origin":
            sp.origin = (sp.origin[0], math.nan)
        elif where == "dir":
            ln.dir = (math.nan, 0.0)
        else:
            ln.baseline_y = -math.inf

    pa = extract(path, provider=_Stub(mutate)).pages[0]
    assert "p000-l0000" not in {ln.id for ln in pa.lines}
    assert pa.dropped_atoms >= 1


def test_nan_word_dropped_and_inverted_boxes_normalized(synth_single) -> None:
    path, _ = synth_single

    def mutate(pages):
        p = pages[0]
        p.words[0].bbox = (0.0, 0.0, math.nan, 1.0)
        w = p.words[1]
        w.bbox = (w.bbox[2], w.bbox[3], w.bbox[0], w.bbox[1])
        ln = p.lines[2]
        ln.bbox = (ln.bbox[2], ln.bbox[1], ln.bbox[0], ln.bbox[3])

    ref = extract(path).pages[0]
    pa = extract(path, provider=_Stub(mutate)).pages[0]
    assert pa.dropped_atoms == 1
    assert [w.id for w in pa.words] == [w.id for w in ref.words[1:]]
    assert pa.words[0].bbox == ref.words[1].bbox
    assert pa.lines[2].bbox == ref.lines[2].bbox
    for b in _all_boxes(pa):
        assert b[0] <= b[2] and b[1] <= b[3] and all(math.isfinite(v) for v in b)


def test_atoms_dropped_diagnostic(synth_single, monkeypatch) -> None:
    from paperparse.config import Config
    from paperparse.context import ParseContext
    from paperparse.stages import extract as stage

    path, _ = synth_single

    def mutate(pages):
        ln = pages[0].lines[0]
        ln.bbox = (math.nan,) * 4

    monkeypatch.setattr(stage, "extract", lambda p: extract(p, provider=_Stub(mutate)))
    ctx = ParseContext(pdf_path=Path(path), config=Config(), llm=None)
    stage.run(ctx)
    diags = [d for d in ctx._pending if d.code == "atoms_dropped"]
    assert len(diags) == 1
    assert diags[0].severity == "warn" and diags[0].page == 0 and diags[0].stage == "extract"
    assert str(ctx.atoms.pages[0].dropped_atoms) in diags[0].message

    monkeypatch.setattr(stage, "extract", extract)
    ctx = ParseContext(pdf_path=Path(path), config=Config(), llm=None)
    stage.run(ctx)
    assert ctx.atoms.pages[0].dropped_atoms == 0
    assert not [d for d in ctx._pending if d.code == "atoms_dropped"]


# ---------------------------------------------------------------- streaming hash

def test_sha256_streamed(tmp_path: Path, synth_two_col, monkeypatch) -> None:
    from paperparse.pdf import extract as ex

    path, _ = synth_two_col
    want = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    assert ex.HASH_CHUNK == 1 << 20
    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail("whole-file read"))
    assert ex._sha256(Path(path)) == want
    monkeypatch.setattr(ex, "HASH_CHUNK", 7)  # odd chunk size, many chunks
    assert ex.extract(path).sha256 == want


@pytest.mark.parametrize("rot,horizontal", [(0, True), (90, False), (180, True), (270, False)])
def test_rect_rule_orientation_follows_display(tmp_path: Path, rot: int,
                                               horizontal: bool) -> None:
    """A thin filled rect (horizontal when unrotated) is a rule in displayed orientation."""
    doc = pymupdf.open()
    doc.new_page(width=ROT_W, height=ROT_H)
    doc[0].draw_rect(pymupdf.Rect(50, 300, 250, 301), fill=(0, 0, 0), color=None)
    doc[0].set_rotation(rot)
    path = tmp_path / "rect_rule.pdf"
    doc.save(path)
    doc.close()
    pa = extract(path).pages[0]
    assert len(pa.rules) == 1 and pa.rules[0].horizontal is horizontal
    r = pa.rules[0]
    arr = _pixels(path, 0)
    ink = _mask_box((arr < 128).all(axis=2))
    assert _contains(ink, (r.x0, r.y0, r.x1, r.y1), 1.0)
    assert ((ink[2] - ink[0]) > (ink[3] - ink[1])) is horizontal


def test_extract_independent_of_quad_corrections_global(attention_pdf: Path) -> None:
    """`import pymupdf4llm` sets TOOLS.unset_quad_corrections(True) process-wide;
    extraction must pin PyMuPDF's default and restore the caller's value."""
    prev = pymupdf.TOOLS.unset_quad_corrections()
    try:
        ref = extract(attention_pdf)
        assert pymupdf.TOOLS.unset_quad_corrections() == prev
        pymupdf.TOOLS.unset_quad_corrections(True)
        again = extract(attention_pdf)
        assert again.pages == ref.pages
        assert again == ref
        assert pymupdf.TOOLS.unset_quad_corrections() is True
    finally:
        pymupdf.TOOLS.unset_quad_corrections(prev)
