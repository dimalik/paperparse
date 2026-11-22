"""Zones and columns (package 16, DESIGN §6.1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from paperparse.layout.columns import (
    assign_column,
    body_font_size,
    classify_lines,
    detect_zones,
    find_gutters,
)
from paperparse.model import Zone
from paperparse.pdf.atoms import Char, Line, PageAtoms, Span
from paperparse.pdf.extract import extract

REPO = Path(__file__).resolve().parent.parent
BERT = REPO / "papers" / "devlin2019-bert" / "arxiv.pdf"

FILLER = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor"


# ---------------------------------------------------------------- builders

def mk_line(page: int, n: int, x0: float, base: float, text: str, size: float = 10.0,
            x1: float | None = None, bold: bool = False,
            direction: tuple[float, float] = (1.0, 0.0)) -> Line:
    width = (x1 - x0) if x1 is not None else 0.5 * size * len(text)
    step = width / max(1, len(text))
    chars = [Char(c, (x0 + i * step, base - 0.75 * size, x0 + (i + 1) * step, base + 0.21 * size))
             for i, c in enumerate(text)]
    bbox = (x0, base - 0.75 * size, x0 + width, base + 0.21 * size)
    sp = Span(text=text, bbox=bbox, font="Times-Bold" if bold else "Times-Roman", size=size,
              flags=16 if bold else 0, color=0, origin=(x0, base), bold=bold, chars=chars)
    return Line(id=f"p{page:03d}-l{n:04d}", page=page, bbox=bbox, spans=[sp], text=text,
                dir=direction, baseline_y=base, src_block=0)


class PB:
    """Tiny page builder."""

    def __init__(self, w: float = 612.0, h: float = 792.0) -> None:
        self.w, self.h = w, h
        self.lines: list[Line] = []

    def add(self, x0: float, base: float, text: str, **kw) -> Line:
        ln = mk_line(0, len(self.lines), x0, base, text, **kw)
        self.lines.append(ln)
        return ln

    def column(self, x0: float, x1: float, y0: float, n: int, lead: float = 12.0,
               size: float = 10.0) -> None:
        for i in range(n):
            self.add(x0, y0 + i * lead, FILLER[: 40 + (i % 3)], x1=x1, size=size)

    def page(self) -> PageAtoms:
        return PageAtoms(index=0, width=self.w, height=self.h, rotation=0,
                         text_layer="native", lines=list(self.lines))


def ncols(zones: list[Zone]) -> list[int]:
    return [len(z.columns) for z in zones]


# ---------------------------------------------------------------- unit tests

def test_body_font_size_is_char_weighted_mode():
    pb = PB()
    pb.column(72, 290, 100, 20, size=10.0)
    pb.add(72, 60, "A Very Large Title", size=17.0)
    pb.add(72, 700, "x" * 300, size=8.0, x1=290)   # many chars, but in a single line
    pb.add(20, 400, "rotated " * 80, size=7.0, direction=(0.0, -1.0))
    assert body_font_size(pb.page()) == 10.0
    assert body_font_size([pb.page()]) == 10.0
    assert body_font_size(pb.lines) == 10.0


def test_single_column_page():
    pb = PB()
    pb.column(72, 540, 100, 40)
    zones = detect_zones(pb.page(), 10.0)
    assert ncols(zones) == [1]
    assert find_gutters(pb.lines, 10.0) == []


def test_two_columns_detected_with_column_ranges():
    pb = PB()
    pb.column(54, 297, 100, 40)
    pb.column(315, 558, 100, 40)
    zones = detect_zones(pb.page(), 10.0)
    assert ncols(zones) == [2]
    (l0, _, l1, _), (r0, _, r1, _) = zones[0].columns
    assert abs(l0 - 54) < 1 and abs(l1 - 297) < 1 and abs(r0 - 315) < 1 and abs(r1 - 558) < 1


def test_three_columns():
    pb = PB()
    for x0, x1 in [(54, 210), (228, 384), (402, 558)]:
        pb.column(x0, x1, 100, 30)
    zones = detect_zones(pb.page(), 10.0)
    assert ncols(zones) == [3]
    xs = [(c[0], c[2]) for c in zones[0].columns]
    assert xs == sorted(xs)


def test_spanning_title_and_abstract_form_full_width_zone():
    pb = PB()
    pb.add(150, 70, "A Title That Crosses The Gutter Of The Page", size=16, x1=460)
    pb.add(54, 100, "Abstract", size=11, bold=True)
    for i in range(3):
        pb.add(54, 116 + 12 * i, FILLER, x1=558)
    pb.column(54, 297, 170, 30)
    pb.column(315, 558, 170, 30)
    zones = detect_zones(pb.page(), 10.0)
    assert ncols(zones) == [1, 2]
    assert zones[0].bbox[3] < zones[1].bbox[1]


def test_spanning_hint_splits_zones_and_last_caption_line_joins_band():
    pb = PB()
    pb.column(54, 297, 80, 12)
    pb.column(315, 558, 80, 12)
    # full-width caption: two crossing lines plus a short last line (left of gutter)
    pb.add(54, 360, FILLER, x1=558, size=9)
    pb.add(54, 371, FILLER, x1=558, size=9)
    tail = pb.add(54, 382, "end of caption.", size=9, x1=120)
    pb.column(54, 297, 420, 12)
    pb.column(315, 558, 420, 12)
    figure = (100.0, 230.0, 500.0, 345.0)
    zones = detect_zones(pb.page(), 10.0, [figure])
    assert ncols(zones) == [2, 1, 2]
    mid = zones[1]
    assert mid.bbox[1] <= figure[1] and mid.bbox[3] >= tail.bbox[3]


def test_two_columns_with_short_column_still_split_by_voters():
    pb = PB()
    pb.column(54, 297, 100, 30)
    pb.column(315, 558, 100, 2)   # only two (long, body-size) lines on the right
    zones = detect_zones(pb.page(), 10.0)
    assert ncols(zones) == [2]


def test_figure_labels_do_not_create_columns():
    pb = PB()
    pb.column(72, 540, 100, 20)
    for i in range(6):            # short small labels on both sides of the page centre
        pb.add(100, 400 + 10 * i, f"label {i}", size=7)
        pb.add(400, 400 + 10 * i, f"label {i}", size=7)
    pb.column(72, 540, 500, 15)
    assert ncols(detect_zones(pb.page(), 10.0)) == [1]


def test_margin_furniture_excluded_from_zones():
    pb = PB()
    head = pb.add(250, 36, "Running Header 2026", size=8, x1=360)
    num = pb.add(300, 770, "7", size=10, x1=305)
    pb.column(54, 297, 100, 40)
    pb.column(315, 558, 100, 40)
    page = pb.page()
    pl = classify_lines(page, 10.0)
    assert [ln.id for ln in pl.top] == [head.id] and [ln.id for ln in pl.bottom] == [num.id]
    zones = detect_zones(page, 10.0)
    assert ncols(zones) == [2]
    assert zones[0].bbox[1] > head.bbox[3]


def test_assign_column():
    z = Zone(bbox=(54, 100, 558, 700), columns=[(54, 100, 297, 700), (315, 100, 558, 700)])
    assert assign_column(z, (60, 110, 290, 120)) == 0
    assert assign_column(z, (320, 110, 550, 120)) == 1
    assert assign_column(z, (100, 110, 500, 120)) is None
    assert assign_column(z, (299, 110, 300, 120)) in (0, 1)   # in the gutter: nearest
    assert assign_column(z, (290, 110, 310, 120)) == 0        # slight intrusion
    single = Zone(bbox=(72, 0, 540, 700), columns=[(72, 0, 540, 700)])
    assert assign_column(single, (0, 0, 10, 10)) == 0


# ---------------------------------------------------------------- fixtures / real PDFs

@pytest.fixture(scope="module")
def two_zones(synth_two_col):
    path, spec = synth_two_col
    atoms = extract(path)
    body = body_font_size(atoms)
    return [detect_zones(p, body) for p in atoms.pages], spec


def test_synth_two_col_page0_zones(two_zones):
    zones, spec = two_zones
    z0 = zones[0]
    assert ncols(z0) == [1, 2]
    assert z0[0].bbox[3] < z0[1].bbox[1]
    for (cx0, _, cx1, _), (sx0, sx1) in zip(z0[1].columns, spec.columns[0], strict=True):
        assert abs(cx0 - sx0) <= 6 and abs(cx1 - sx1) <= 6


def test_synth_two_col_page1_three_zones(two_zones):
    zones, spec = two_zones
    z1 = zones[1]
    assert ncols(z1) == [2, 1, 2]
    top, mid, bot = z1
    assert top.bbox[3] <= mid.bbox[1] and mid.bbox[3] <= bot.bbox[1]
    for z in (top, bot):
        for (cx0, _, cx1, _), (sx0, sx1) in zip(z.columns, spec.columns[1], strict=True):
            assert abs(cx0 - sx0) <= 6 and cx1 <= sx1 + 6


def test_synth_single_one_column(synth_single):
    path, _ = synth_single
    atoms = extract(path)
    body = body_font_size(atoms)
    for p in atoms.pages:
        assert all(len(z.columns) == 1 for z in detect_zones(p, body))


@pytest.mark.needs_paper
def test_attention_single_column(attention_pdf):
    atoms = extract(attention_pdf)
    body = body_font_size(atoms)
    assert body == 10.0
    for p in atoms.pages:
        zones = detect_zones(p, body)
        assert zones, p.index
        assert all(len(z.columns) == 1 for z in zones), p.index


@pytest.mark.skipif(not BERT.exists(), reason="papers/devlin2019-bert/arxiv.pdf missing")
def test_bert_two_column_pages():
    atoms = extract(BERT)
    body = body_font_size(atoms)
    multi = sum(1 for p in atoms.pages
                if any(len(z.columns) == 2 for z in detect_zones(p, body)))
    assert multi >= 0.8 * len(atoms.pages)


# ---------------------------------------------------------------- bounded histogram (PKG-36)

def _spy_bins(monkeypatch) -> list[int]:
    from paperparse.layout import columns as mod

    sizes: list[int] = []
    real = mod._coverage

    def spy(boxes, ax0, bw, nb):
        cov = real(boxes, ax0, bw, nb)
        sizes.append(len(cov))
        return cov

    monkeypatch.setattr(mod, "_coverage", spy)
    return sizes


def _segment_all(page: PageAtoms) -> None:
    from paperparse.layout.segments import segment_groups

    zones = detect_zones(page, 10.0)
    groups = segment_groups(page, zones, 10.0)
    assert sorted(ln.id for g in groups for ln in g.lines) == sorted(ln.id for ln in page.lines)


def test_histogram_extreme_coordinates_are_clipped_and_bounded(monkeypatch):
    import time

    from paperparse.config import LayoutConfig

    sizes = _spy_bins(monkeypatch)
    pb = PB()
    pb.column(54, 297, 100, 20)
    pb.column(315, 558, 100, 20)
    pb.add(-1e9, 400, FILLER, x1=200)
    pb.add(400, 412, FILLER, x1=1e9)
    page = pb.page()
    t = time.perf_counter()
    _segment_all(page)
    # without the page rectangle the bin count is still capped (the bin width grows)
    find_gutters(page.lines, 10.0)
    small = LayoutConfig(max_histogram_bins=64)
    assert len(find_gutters(page.lines, 10.0, small, page_size=(page.width, page.height))) <= 1
    assert time.perf_counter() - t < 1.0
    cap = LayoutConfig().max_histogram_bins
    assert sizes and max(sizes[:-1]) <= cap and sizes[-1] <= 64
    # clipped to the page: the two columns are still found
    assert ncols(detect_zones(page, 10.0)) == [2]


def test_histogram_skips_non_finite_lines(monkeypatch):
    import time

    sizes = _spy_bins(monkeypatch)
    pb = PB()
    pb.column(54, 297, 100, 20)
    pb.column(315, 558, 100, 20)
    pb.add(float("nan"), 400, FILLER, x1=300)
    pb.add(60, 412, FILLER, x1=float("inf"))
    page = pb.page()
    t = time.perf_counter()
    g = find_gutters(page.lines, 10.0, page_size=(page.width, page.height))
    zones = detect_zones(page, 10.0)
    _segment_all(page)
    assert time.perf_counter() - t < 1.0
    assert len(g) == 1 and ncols(zones)[:1] == [2]
    assert sizes and max(sizes) <= 8192
