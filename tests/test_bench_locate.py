"""Tests for bench.locate.PdfIndex on the synthetic PDFs."""

from __future__ import annotations

import pytest

from fixtures import synth as S
from paperparse.bench.locate import Location, PdfIndex
from paperparse.pdf.atoms import DocAtoms, Line, PageAtoms, Span
from paperparse.pdf.extract import extract


@pytest.fixture(scope="module")
def idx(synth_two_col) -> PdfIndex:
    return PdfIndex(extract(synth_two_col[0]))


@pytest.fixture(scope="module")
def idx1(synth_single) -> PdfIndex:
    return PdfIndex(extract(synth_single[0]))


def test_body_size_and_columns(idx, idx1) -> None:
    assert idx.body_size == pytest.approx(S.BODY)
    assert idx.two_column(0) and idx.two_column(1)
    assert idx1.body_size == pytest.approx(S.S_BODY_SIZE)
    assert not idx1.two_column(0)


def test_column_of(idx, idx1) -> None:
    assert idx.column_of(0, (60, 300, 290, 310)) == 0
    assert idx.column_of(0, (320, 300, 550, 310)) == 1
    assert idx.column_of(0, (60, 100, 550, 110)) is None  # full width
    assert idx.column_of(0, (250, 100, 312, 110)) == 0  # crosses by < 10 pt on one side
    assert idx1.column_of(0, (60, 300, 290, 310)) is None


def test_source_blocks_map_to_lines(idx) -> None:
    b = next(b for b in idx.blocks if "parsingacademicpapers" in b.text)
    assert b.page == 0 and len(b.lines) >= 6
    assert len(b.line_of) == len(b.text)
    assert b.line_of[0] == 0 and b.line_of[-1] == len(b.lines) - 1


def test_locate_single_block(idx) -> None:
    loc = idx.locate("The method is intentionally trivial.")
    assert isinstance(loc, Location)
    assert loc.page == 0 and loc.column == 1 and not loc.cross_block
    assert len(loc.line_ids) == 1
    ln = idx.atoms.line(loc.line_ids[0])
    assert loc.bbox == ln.bbox


def test_locate_multiline_bbox_covers_touched_lines(idx) -> None:
    frag = "Text is drawn line by line so that every line break is known exactly."
    loc = idx.locate(frag)
    assert loc is not None and len(loc.line_ids) >= 2
    lines = [idx.atoms.line(i) for i in loc.line_ids]
    assert loc.bbox[1] == min(ln.bbox[1] for ln in lines)
    assert loc.bbox[3] == max(ln.bbox[3] for ln in lines)


def test_locate_hyphenation_and_dash_robust(idx) -> None:
    assert idx.locate("the popular neural architecture called the transformer.") is not None
    assert idx.locate("in genuine compounds such as state of the art results") is not None
    assert idx.locate("Journal of Tests, 12(3):45-67, 2021.") is not None


def test_locate_missing(idx) -> None:
    assert idx.locate("This sentence is nowhere in the document at all.") is None
    assert idx.locate("") is None
    assert idx.count("This sentence is nowhere") == 0


def test_locate_cross_block(synth_two_col, idx) -> None:
    left, right = synth_two_col[1].cross_column_pairs[0]
    loc = idx.locate(f"{left} {right}")
    assert loc is not None and loc.cross_block
    assert loc.page == 0 and loc.column == 0
    assert loc.page2 == 0 and loc.column2 == 1 and not loc.wrapped
    lid = idx.locate(left)
    rid = idx.locate(right)
    assert lid is not None and rid is not None
    assert loc.bbox == lid.bbox
    assert set(lid.line_ids) | set(rid.line_ids) == set(loc.line_ids)


def test_locate_cross_page(idx) -> None:
    # end of the method paragraph (page 0) + start of results paragraph (page 1)
    frag = "last body paragraph of the first page. Table 1 summarizes the results"
    loc = idx.locate(frag)
    assert loc is not None and loc.cross_block and loc.page == 0 and loc.page2 == 1


def test_locate_after_ordering(idx) -> None:
    # "Synthetic Conference 2026" is on both pages (same block position)
    cands = idx.candidates("Synthetic Conference 2026")
    assert [c.page for c in cands] == [0, 1]
    first = idx.locate("Synthetic Conference 2026")
    assert first is not None and first.page == 0
    second = idx.locate("Synthetic Conference 2026", after=first)
    assert second is not None and second.page == 1 and not second.wrapped


def test_locate_after_later_than_all_returns_first(idx) -> None:
    late = Location(page=1, bbox=(0, 780, 10, 790), line_ids=[], column=1, cross_block=False)
    loc = idx.locate("Synthetic Conference 2026", after=late)
    assert loc is not None and loc.page == 0 and loc.wrapped


def test_count(idx) -> None:
    assert idx.count("Synthetic Conference 2026") == 2
    assert idx.count("The method is intentionally trivial.") == 1
    assert idx.count("the") > 10


def test_locate_words(idx) -> None:
    ws = idx.locate_words("28.4", 1)
    assert ws is not None and [w.text for w in ws] == ["28.4"]
    ws = idx.locate_words("Synthetic results.", 1)
    assert ws is not None and len(ws) == 2
    assert idx.locate_words("28.4", 0) is None
    assert idx.locate_words("28.4", 1, bbox=(0, 0, 100, 100)) is None
    tb = (S.TABLE_RULE_X[0], S.TABLE_RULE_YS[0], S.TABLE_RULE_X[1], S.TABLE_RULE_YS[-1])
    assert idx.locate_words("213M", 1, bbox=tb) is not None


def test_locate_cross_block_split_inside_a_hyphenated_word(tmp_path) -> None:
    """PKG-15: a word hyphenated across two source blocks ("de-" | "tection")."""
    import pymupdf

    p = tmp_path / "hyph.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.insert_text((72, 100), "Hosang et al. asked how good are de-", fontsize=10)
    page.insert_text((320, 400), "tection proposals, really? in BMVC 2014.", fontsize=10)
    doc.save(p)
    idx = PdfIndex(extract(p))
    assert len(idx.page_blocks[0]) == 2
    loc = idx.locate("How good are detection proposals, really?")
    assert loc is not None and loc.cross_block and loc.page == 0
    assert len(loc.line_ids) == 2


# ---------------------------------------------------------------- hand-built index (PKG-38)

def _hb(blocks: list[tuple[str, float]], *, pages: int = 1) -> PdfIndex:
    """One line per source block: (text, top y) on page 0; `pages` extra empty pages."""
    lines = []
    for n, (text, y) in enumerate(blocks):
        bbox = (60.0, y, 60.0 + 5.0 * len(text), y + 12.0)
        sp = Span(text=text, bbox=bbox, font="Times-Roman", size=10.0, flags=0, color=0,
                  origin=(60.0, y + 10.0))
        lines.append(Line(id=f"p000-l{n:04d}", page=0, bbox=bbox, spans=[sp], text=text,
                          dir=(1.0, 0.0), baseline_y=y + 10.0, src_block=n))
    pas = [PageAtoms(index=0, width=600, height=800, rotation=0, text_layer="native",
                     lines=lines)]
    pas += [PageAtoms(index=p, width=600, height=800, rotation=0, text_layer="native",
                      lines=[]) for p in range(1, pages)]
    return PdfIndex(DocAtoms(path="x.pdf", sha256="0", pages=pas))


def test_repeated_string_in_one_block_gives_all_offsets() -> None:
    idx = _hb([("we repeat this phrase and then we repeat this phrase again", 100)])
    cands = idx.candidates("we repeat this phrase")
    assert len(cands) == 2
    assert cands[0].offset < cands[1].offset
    assert idx.count("we repeat this phrase") == 2
    # the second occurrence is strictly after the first one
    nxt = idx.locate("we repeat this phrase", after=cands[0])
    assert nxt is not None and nxt.offset == cands[1].offset and not nxt.wrapped


def test_cross_block_right_part_before_left_part_is_no_match() -> None:
    frag = "the left half ends here and the right half starts there"
    # right half only in a block ABOVE the block ending with the left half
    idx = _hb([("and the right half starts there and more", 100),
               ("some text before the left half ends here", 300)])
    assert idx.candidates(frag) == []
    assert idx.locate(frag) is None
    assert idx.count(frag) == 0
    # control: the same right half in a block BELOW is a cross-block match
    idx2 = _hb([("some text before the left half ends here", 300),
                ("and the right half starts there and more", 500)])
    cands = idx2.candidates(frag)
    assert len(cands) == 1 and cands[0].cross_block
    assert cands[0].page == 0 and cands[0].page2 == 0 and cands[0].column2 is None
    assert idx2.count(frag) == 1


def test_count_adds_cross_block_matches() -> None:
    frag = "the left half ends here and the right half starts there"
    idx = _hb([("some text before the left half ends here", 300),
               ("and the right half starts there and more", 500),
               ("the left half ends here and the right half starts there", 600)])
    assert idx.occurs(frag)
    assert idx.count(frag) == 2  # one single-block occurrence + one cross-block match
    assert [c.cross_block for c in idx.candidates(frag)] == [False]


def test_locate_after_wraps_only_when_nothing_follows() -> None:
    idx = _hb([("a marker sentence here", 100), ("filler text in between", 200),
               ("a marker sentence here", 300)])
    late = Location(page=0, bbox=(60, 400, 100, 412), line_ids=[], column=None,
                    cross_block=False)
    w = idx.locate("a marker sentence here", after=late)
    assert w is not None and w.wrapped and w.bbox[1] == 100
    mid = Location(page=0, bbox=(60, 200, 100, 212), line_ids=[], column=None,
                   cross_block=False)
    ok = idx.locate("a marker sentence here", after=mid)
    assert ok is not None and not ok.wrapped and ok.bbox[1] == 300
    # candidates themselves are never wrapped
    assert not any(c.wrapped for c in idx.candidates("a marker sentence here"))


def test_count_cross_block_with_short_right_part() -> None:
    """A test string may end a few characters into the next block: it is counted, so
    uniqueness checks see it (and, since PKG-85, located as a block chain)."""
    idx = _hb([("some text before the left half ends here", 300),
               ("and the right half starts there and more", 500)])
    s = "the left half ends here and"
    # PKG-85: the last part of a chain of consecutive blocks may be shorter than
    # CROSS_MIN, so the string is now located too (two-block chain, fallback)
    (c,) = idx.candidates(s)
    assert c.cross_block and c.bbox[1] == 300 and len(c.line_ids) == 2
    assert idx.count(s) == 1
    # a right part before the left part is not counted either
    idx2 = _hb([("and the right half starts there and more", 100),
                ("some text before the left half ends here", 300)])
    assert idx2.count(s) == 0


# ---------------------------------------------------------------- PKG-20261117-45 (H3)

def test_starts_line_and_number_prefix() -> None:
    from paperparse.bench.locate import SECTION_NUMBER

    idx = _hb([("4.2 Invented Sprockets", 100),
               ("we compare invented sprockets with gears", 130),
               ("Invented sprockets. A run-in head starts this line.", 160),
               ("IV. INVENTED GEARS", 190),
               ("a invented gears line that starts with an article", 220)])
    sprockets = idx.candidates("Invented Sprockets")
    assert [idx.starts_line(c) for c in sprockets] == [False, False, True]
    assert [idx.starts_line(c, number_prefix=True) for c in sprockets] == [True, False, True]
    gears = idx.candidates("Invented Gears")
    assert [idx.starts_line(c, number_prefix=True) for c in gears] == [True, False]
    # locate(line_start=True) skips the mid-line prose occurrence
    loc = idx.locate("Invented Sprockets", after=sprockets[0], line_start=True)
    assert loc is not None and loc.offset == 0 and loc.bbox[1] == 160 and not loc.wrapped
    assert idx.locate("compare invented sprockets", line_start=True) is None
    for tok, ok in [("3", True), ("3.1.", True), ("a.", True), ("b.2", True), ("iv.", True),
                    ("appendixb", True), ("a", False), ("the", False), ("(a)", False)]:
        assert bool(SECTION_NUMBER.fullmatch(tok)) is ok, tok


def test_starts_line_second_line_of_block() -> None:
    """A match at the start of the second line of a multi-line block is line-anchored."""
    lines = []
    for n, (text, y) in enumerate([("the paragraph ends here.", 100),
                                   ("Invented Widgets", 115)]):
        bbox = (60.0, y, 60.0 + 5.0 * len(text), y + 12.0)
        sp = Span(text=text, bbox=bbox, font="Times-Roman", size=10.0, flags=0, color=0,
                  origin=(60.0, y + 10.0))
        lines.append(Line(id=f"p000-l{n:04d}", page=0, bbox=bbox, spans=[sp], text=text,
                          dir=(1.0, 0.0), baseline_y=y + 10.0, src_block=0))
    idx = PdfIndex(DocAtoms(path="x.pdf", sha256="0", pages=[PageAtoms(
        index=0, width=600, height=800, rotation=0, text_layer="native", lines=lines)]))
    (c,) = idx.candidates("Invented Widgets")
    assert c.offset > 0 and idx.starts_line(c)
    (d,) = idx.candidates("ends here")
    assert not idx.starts_line(d)


# ---------------------------------------------------------------- PKG-20261118-85 (chains)

_BODY_TXT = "body text of an invented paragraph that fills a whole line"  # >= 25 chars


def _mb(blocks: list[tuple[int, str, float]], *, n_pages: int = 1,
        sizes: dict[int, float] | None = None, x0: dict[int, float] | None = None
        ) -> PdfIndex:
    """One line per source block: (page, text, top y), in the given (extraction) order;
    font size 10 unless `sizes` maps the block's position to another size; x0 60 unless
    `x0` maps it to another left edge."""
    per_page: dict[int, list[Line]] = {p: [] for p in range(n_pages)}
    for n, (page, text, y) in enumerate(blocks):
        size = (sizes or {}).get(n, 10.0)
        left = (x0 or {}).get(n, 60.0)
        bbox = (left, y, left + 0.5 * size * len(text) * 0.8, y + 1.2 * size)
        sp = Span(text=text, bbox=bbox, font="Times-Roman", size=size, flags=0, color=0,
                  origin=(left, y + size))
        k = len(per_page[page])
        per_page[page].append(Line(id=f"p{page:03d}-l{k:04d}", page=page, bbox=bbox,
                                   spans=[sp], text=text, dir=(1.0, 0.0),
                                   baseline_y=y + size, src_block=k))
    pas = [PageAtoms(index=p, width=600, height=800, rotation=0, text_layer="native",
                     lines=per_page[p]) for p in range(n_pages)]
    return PdfIndex(DocAtoms(path="x.pdf", sha256="0", pages=pas))


class _Today(PdfIndex):
    """The locator before PKG-85: no block chains."""

    def _chain_candidates(self, q: str) -> list[Location]:
        return []


def _today(idx: PdfIndex) -> PdfIndex:
    return _Today(idx.atoms)


_FOUR = ["a sentence printed with large leading", "so that every printed line",
         "becomes its own source block", "in the text layer of this file"]


def test_chain_four_one_line_blocks() -> None:
    idx = _mb([(0, _BODY_TXT, 80)] + [(0, t, 100 + 30 * k) for k, t in enumerate(_FOUR)]
              + [(0, _BODY_TXT, 300)])
    frag = " ".join(_FOUR)
    loc = idx.locate(frag)
    assert loc is not None and loc.cross_block and loc.page == 0 and loc.page2 == 0
    assert loc.line_ids == ["p000-l0001", "p000-l0002", "p000-l0003", "p000-l0004"]
    assert loc.offset == 0 and loc.bbox[1] == 100
    assert idx.count(frag) == 1 and not idx.occurs(frag)
    # a fragment starting inside the first block and ending inside the last one
    part = "printed with large leading so that every printed line becomes its own " \
           "source block in the text"
    loc2 = idx.locate(part)
    assert loc2 is not None and len(loc2.line_ids) == 4 and loc2.offset > 0
    assert _today(idx).locate(frag) is None and _today(idx).locate(part) is None


def test_chain_last_part_three_characters() -> None:
    idx = _mb([(0, "the first part of this sentence ends at the end of", 100),
               (0, "its block and the rest follows below", 130)])
    frag = "the first part of this sentence ends at the end of its"
    loc = idx.locate(frag)
    assert loc is not None and loc.cross_block and loc.line_ids == ["p000-l0000",
                                                                    "p000-l0001"]
    assert _today(idx).locate(frag) is None
    # the minimum stays on the first part: 3 characters at the end of a block do not start
    # a chain
    idx2 = _mb([(0, "some earlier words and then the", 100),
                (0, "continuation of the sentence goes on and on", 130)])
    assert idx2.candidates("the continuation of the sentence goes on") == []


def _three_pages(between: list[tuple[int, str, float]], sizes: dict[int, float] | None
                 = None) -> PdfIndex:
    """Three pages with a running head on top and a page number at the bottom of each;
    page 0 ends with "... continues on" and page 1 starts with "the next page ...";
    `between` blocks are inserted at the top of page 1 (after its running head)."""
    head = "Invented Journal of Running Heads and Page Furniture"
    blocks: list[tuple[int, str, float]] = []
    for p in range(3):
        blocks.append((p, head, 30))
        if p == 1:
            blocks += between
        start = 100 + 30 * len(between) if p == 1 else 100
        for k in range(8):
            if p == 0 and k == 7:
                blocks.append((0, "this invented sentence of the paper continues on", 100 + 30 * k))
            elif p == 1 and k == 0:
                blocks.append((1, "the next page after the furniture lines", start))
            else:
                blocks.append((p, f"{_BODY_TXT} number {p} {k}", start + 30 * k))
        blocks.append((p, str(p + 1), 760))
    return _mb(blocks, n_pages=3, sizes=sizes)


_PAGE_FRAG = "this invented sentence of the paper continues on the next page after the"


def test_chain_across_page_break_behind_running_head_and_page_number() -> None:
    idx = _three_pages([])
    loc = idx.locate(_PAGE_FRAG)
    assert loc is not None and loc.cross_block and loc.page == 0 and loc.page2 == 1
    lines = [idx.atoms.line(i).text for i in loc.line_ids]
    assert lines == ["this invented sentence of the paper continues on",
                     "the next page after the furniture lines"]
    assert _today(idx).locate(_PAGE_FRAG) is not None  # two blocks: found today as well
    # the chain is the fallback: with the right part shorter than CROSS_MIN today's search
    # finds nothing and the chain passes over the page number and the running head
    short = "this invented sentence of the paper continues on the"
    loc2 = idx.locate(short)
    assert _today(idx).locate(short) is None
    assert loc2 is not None and loc2.page2 == 1
    assert [idx.atoms.line(i).text for i in loc2.line_ids][-1].startswith("the next page")


def test_chain_across_page_break_behind_a_float() -> None:
    fig = [(1, "0.0 0.5 1.0", 60), (1, "epoch", 75), (1, "Figure 3: An invented plot.", 90)]
    # float lines in a small font; their position in the extraction order is 1..3 of page 1
    idx = _three_pages(fig, sizes={11: 8.0, 12: 8.0, 13: 8.0})
    short = "this invented sentence of the paper continues on the"
    loc = idx.locate(short)
    assert loc is not None and loc.page == 0 and loc.page2 == 1
    assert idx.atoms.line(loc.line_ids[-1]).text.startswith("the next page")
    assert _today(idx).locate(short) is None


def test_chain_skips_blocks_only_at_a_page_or_column_break() -> None:
    # a short non-body block between the two parts in the same column of one page: the
    # parts are not adjacent, no match
    idx = _mb([(0, _BODY_TXT, 70), (0, "the first part of this sentence ends here", 100),
               (0, "x = 1", 130), (0, "and the rest follows", 160)])
    frag = "the first part of this sentence ends here and"  # last part < CROSS_MIN
    assert _today(idx).candidates(frag) == []
    assert idx.candidates(frag) == []
    # control: the same in two columns (left part in the left column, rest at the top of
    # the right one)
    rows = [(0, f"{_BODY_TXT[:40]} {k}", 100 + 20 * k) for k in range(10)]
    idx2 = _mb(rows + [(0, "the first part of this sentence ends here", 300),
                       (0, "x = 1", 90), (0, "and the rest follows here too", 120)]
               + [(0, f"{_BODY_TXT[:40]} r{k}", 150 + 20 * k) for k in range(10)],
               x0={10: 60.0, 11: 320.0, 12: 320.0, **{13 + k: 320.0 for k in range(10)}})
    assert idx2.two_column(0)
    assert _today(idx2).candidates(frag) == []
    loc = idx2.locate(frag)
    assert loc is not None and loc.column == 0 and loc.column2 == 1
    assert idx2.atoms.line(loc.line_ids[-1]).text.startswith("and the rest")


def test_two_block_location_unchanged() -> None:
    idx = _hb([("some text before the left half ends here", 300),
               ("and the right half starts there and more", 500)])
    frag = "the left half ends here and the right half starts there"
    assert idx.locate(frag) == _today(idx).locate(frag)
    assert idx.candidates(frag) == _today(idx).candidates(frag)
    assert len(idx.candidates(frag)) == 1


def test_chain_parts_in_wrong_order_not_located() -> None:
    # extraction order is first, second, third, but the second part lies ABOVE the first
    idx = _mb([(0, "a sentence printed with large leading", 200),
               (0, "so that every printed line", 100),
               (0, "becomes its own source block", 230)])
    frag = "a sentence printed with large leading so that every printed line becomes its"
    assert idx.candidates(frag) == [] and idx.locate(frag) is None
    assert idx.count(frag) == 0
    # parts present but not in the order of the fragment
    idx2 = _mb([(0, "so that every printed line", 100),
                (0, "a sentence printed with large leading", 130),
                (0, "becomes its own source block", 160)])
    assert idx2.candidates(frag) == []


def test_count_of_unique_string_not_raised_by_chains() -> None:
    s = "an invented test string of exactly twelve words printed once in full"
    idx = _mb([(0, f"{s} here.", 100), (0, _BODY_TXT, 130),
               (0, "an invented test string of", 200), (0, "exactly twelve words printed", 230),
               (0, "once in full elsewhere", 260)])
    assert len(s.split()) == 12
    from paperparse.textnorm import squash

    assert len(idx._chain_candidates(squash(s))) == 1  # a chain match exists ...
    assert idx.count(s) == 1 and idx.occurs(s)  # ... but the string is unique as today
    (c,) = idx.candidates(s)
    assert not c.cross_block and c.bbox[1] == 100
    assert _today(idx).count(s) == 1


# ---------------------------------------------------------------- PKG-20261118-97 rule R

def _rows(blocks: list[list[tuple[str, float, float]]]) -> PdfIndex:
    """Source blocks of lines (text, x0, top y) on page 0; width 5 pt per character,
    height 12 pt; the lines of one inner list share a source block."""
    lines = []
    for b, blk in enumerate(blocks):
        for text, x0, y in blk:
            bbox = (x0, y, x0 + 5.0 * len(text), y + 12.0)
            sp = Span(text=text, bbox=bbox, font="Times-Roman", size=10.0, flags=0, color=0,
                      origin=(x0, y + 10.0))
            lines.append(Line(id=f"p000-l{len(lines):04d}", page=0, bbox=bbox, spans=[sp],
                              text=text, dir=(1.0, 0.0), baseline_y=y + 10.0, src_block=b))
    return PdfIndex(DocAtoms(path="x.pdf", sha256="0", pages=[PageAtoms(
        index=0, width=600, height=800, rotation=0, text_layer="native", lines=lines)]))


def _prefix(idx: PdfIndex, title: str = "Invented Gadgets") -> str | None:
    loc = idx.locate(title, line_start=True)
    assert loc is not None
    return idx.line_prefix(loc, [title], title)


def test_line_prefix_label_in_separate_line_of_same_row() -> None:
    """Label "A." and title cut into two Lines of one block on one printed row."""
    idx = _rows([[("A.", 60, 100), ("Invented Gadgets", 75, 100)]])
    loc = idx.locate("Invented Gadgets", line_start=True)
    assert loc.offset == 2 and len(loc.line_ids) == 1  # the Location itself is unchanged
    assert idx.line_prefix(loc, ["Invented Gadgets"], "Invented Gadgets") == "A."


def test_line_prefix_label_three_lines_row_above_not_read() -> None:
    idx = _rows([[("an invented line on the row above", 60, 80), ("IV.", 60, 100),
                  ("Invented Gadgets", 80, 100)]])
    assert _prefix(idx) == "IV."


def test_line_prefix_previous_line_on_row_above_gives_empty() -> None:
    idx = _rows([[("A.", 60, 80), ("Invented Gadgets", 60, 100)]])
    assert _prefix(idx) == ""


def test_line_prefix_previous_same_row_line_is_prose() -> None:
    idx = _rows([[("we use the", 60, 100), ("Invented Gadgets", 115, 100)]])
    assert _prefix(idx) == ""


def test_line_prefix_previous_line_overlapping_horizontally_not_in_front() -> None:
    idx = _rows([[("A.", 60, 100), ("Invented Gadgets", 65, 100)]])  # x1 70 > x0 65 + 1
    assert _prefix(idx) == ""


def test_line_prefix_label_in_same_line_unchanged() -> None:
    idx = _rows([[("A. Invented Gadgets", 60, 100)]])
    assert _prefix(idx) == "A."


def test_line_prefix_label_in_other_block_not_read() -> None:
    """Rule R reads only Lines of the match's own source block."""
    idx = _rows([[("A.", 60, 100)], [("Invented Gadgets", 75, 100)]])
    assert _prefix(idx) == ""
