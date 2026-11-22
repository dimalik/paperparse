"""PKG-99: `reference` param `index_printed` — the number printed in front of a
bibliography entry (``PdfIndex.entry_label``, ``testgen.printed_numbers``) and its use by
the scorer. Invented entries on hand-built atoms."""

from __future__ import annotations

from typing import Any

from paperparse.bench.locate import EntryLabel, Location, PdfIndex
from paperparse.bench.schema import BenchTest, GoldDoc, GoldReference
from paperparse.bench.score import _reference_subchecks
from paperparse.bench.testgen import _earliest_lis, align, generate, printed_numbers
from paperparse.model import RefFields, Reference
from paperparse.pdf.atoms import DocAtoms, Line, PageAtoms, Span

SMALL = 8.0  # bibliography type; body lines (if any) are 10 pt


def _line(page: int, n: int, text: str, x0: float, y0: float, block: int,
          size: float = SMALL) -> Line:
    bbox = (x0, y0, x0 + 4.0 * len(text), y0 + 9.0)
    sp = Span(text=text, bbox=bbox, font="Times-Roman", size=size, flags=0, color=0,
              origin=(x0, y0 + 7.0))
    return Line(id=f"p{page:03d}-l{n:04d}", page=page, bbox=bbox, spans=[sp], text=text,
                dir=(1.0, 0.0), baseline_y=y0 + 7.0, src_block=block)


BODY = "Body text of the invented paper, set in the body size of ten points."


def _index(pages: list[list[tuple[str, float, float, int]]]) -> PdfIndex:
    """`pages`: per page, lines as (text, x0, y0, source block); a line given as
    ("BODY", ...) is a 10 pt body-size line."""
    out = []
    for p, spec in enumerate(pages):
        lines = [_line(p, k, BODY, x0, y0, b, 10.0) if t == "BODY" else
                 _line(p, k, t, x0, y0, b) for k, (t, x0, y0, b) in enumerate(spec)]
        out.append(PageAtoms(index=p, width=600, height=800, rotation=0,
                             text_layer="native", lines=lines))
    return PdfIndex(DocAtoms(path="x.pdf", sha256="0", pages=out))


def _at(idx: PdfIndex, line_id: str) -> Location:
    ln = idx.atoms.line(line_id)
    return Location(page=ln.page, bbox=ln.bbox, line_ids=[line_id], column=None,
                    cross_block=False)


def _title(n: int) -> str:
    return f"Invented study number {n} of imaginary sprockets"


# ---------------------------------------------------------------- entry_label

def test_label_on_the_located_line() -> None:
    idx = _index([[("[12] A. Maker. Invented sprockets. 2020.", 50, 100, 0),
                   ("Imaginary Press.", 60, 110, 0)]])
    lab = idx.entry_label(_at(idx, "p000-l0000"))
    assert lab == EntryLabel(form="bracket", number=12, page=0,
                             bbox=idx.atoms.line("p000-l0000").bbox)


def test_label_two_lines_above_in_the_same_block() -> None:
    idx = _index([[("[3] A. Maker and B. Writer.", 50, 100, 0),
                   ("C. Reader and D. Smith.", 60, 110, 0),
                   ("Invented sprockets in imaginary clocks.", 60, 120, 0)]])
    lab = idx.entry_label(_at(idx, "p000-l0002"))
    assert lab is not None and (lab.form, lab.number) == ("bracket", 3)
    assert lab.bbox == idx.atoms.line("p000-l0000").bbox


def test_label_in_the_preceding_block_of_the_page() -> None:
    idx = _index([[("4. A. Maker and B. Writer.", 50, 100, 0),
                   ("Invented sprockets in imaginary clocks.", 60, 110, 1)]])
    lab = idx.entry_label(_at(idx, "p000-l0001"))
    assert lab is not None and (lab.form, lab.number) == ("dot", 4)


def test_no_label_on_the_page_and_the_walk_never_leaves_it() -> None:
    idx = _index([[("[9] A. Maker. Invented sprockets.", 50, 100, 0)],
                  [("Invented sprockets in imaginary clocks.", 60, 100, 0),
                   ("Imaginary Press, 2020.", 60, 110, 1)]])
    assert idx.entry_label(_at(idx, "p001-l0000")) is None
    assert idx.entry_label(_at(idx, "p001-l0001")) is None


def test_label_forms() -> None:
    texts = ["[12] Entry", "12. Entry", "12.", "12.5 percent of sprockets", "12) Entry",
             "[12345] Entry", "  [7]Entry"]
    idx = _index([[(t, 50, 100, 0)] for t in texts])  # one page each
    got = [idx.entry_label(_at(idx, f"p{k:03d}-l0000")) for k in range(7)]
    assert [(g.form, g.number) if g else None for g in got] == [
        ("bracket", 12), ("dot", 12), ("dot", 12), None, None, None, ("bracket", 7)]


def test_entry_label_key_side_from_the_label_line() -> None:
    idx = _index([[("[1] Left", 50, 300, 0), ("[2] Right", 320, 100, 1)]])
    a = idx.entry_label(_at(idx, "p000-l0000"))
    b = idx.entry_label(_at(idx, "p000-l0001"))
    assert a is not None and b is not None
    assert idx.entry_label_key(a) == (0, 0, 300, 50)
    assert idx.entry_label_key(b) == (0, 1, 100, 320)


# ---------------------------------------------------------------- printed_numbers

def _bib(entries: list[tuple[str, float, float]], page: int = 0,
         extra_pages: list[list[tuple[str, float, float, int]]] | None = None):
    """One entry per source block; returns (index, located) with ref ids r1.. in the
    order of `entries`."""
    spec = [(t, x0, y0, k) for k, (t, x0, y0) in enumerate(entries)]
    pages = [*(extra_pages or []), spec]
    idx = _index(pages)
    p = len(pages) - 1
    located = [(f"r{k + 1}", _at(idx, f"p{p:03d}-l{k:04d}")) for k in range(len(entries))]
    return idx, located


def test_two_columns_in_small_type_keep_their_numbers() -> None:
    # 5 entries down the left half, 5 down the right half, at interleaved heights; no
    # body-size line on the page, so two_column() says False
    left = [(f"[{n}] {_title(n)}", 50, 100 + 40 * n) for n in range(1, 6)]
    right = [(f"[{n}] {_title(n)}", 320, 90 + 40 * (n - 5)) for n in range(6, 11)]
    body = [("BODY", 50, 100 + 12 * k, 0) for k in range(40)]
    idx, located = _bib(left + right, extra_pages=[body])
    assert idx.body_size == 10.0 and not idx.two_column(1)
    assert printed_numbers(idx, located, 10) == {f"r{n}": n for n in range(1, 11)}
    # the same entries on a single-column page
    one = [(f"[{n}] {_title(n)}", 50, 100 + 20 * n) for n in range(1, 11)]
    idx, located = _bib(one)
    assert printed_numbers(idx, located, 10) == {f"r{n}": n for n in range(1, 11)}


def test_year_at_a_line_start_is_dropped_by_the_range() -> None:
    entries = [(f"[{n}] {_title(n)}", 50, 100 + 20 * n) for n in range(1, 11)]
    entries.append(("2019. Imaginary Press, a wrapped line.", 60, 330))
    idx, located = _bib(entries)
    entries2 = [(f"{n}. {_title(n)}", 50, 100 + 20 * n) for n in range(1, 11)]
    entries2.append(("2019. Imaginary Press, a wrapped line.", 60, 330))
    idx2, located2 = _bib(entries2)
    got = printed_numbers(idx2, located2, 11)
    assert got is not None and got["r11"] is None
    assert all(got[f"r{n}"] == n for n in range(1, 11))
    assert printed_numbers(idx, located, 11) is not None  # bracket form: 2019. is other form


def test_stray_number_inside_an_entry_is_dropped() -> None:
    # entry [3] wraps onto a line that starts with "12." (a page range): out of sequence,
    # so outside the increasing run; the entry [12] keeps its number
    spec = [(f"{n}. {_title(n)}", 50.0, 100.0 + 30 * n, n) for n in range(1, 21)]
    spec.append(("12. Imaginary pages of the sprocket journal.", 60.0, 100.0 + 30 * 3 + 10, 3))
    idx = _index([spec])
    located = [(f"r{k + 1}", _at(idx, f"p000-l{k:04d}")) for k in range(20)]
    located.append(("r21", _at(idx, "p000-l0020")))  # located on the stray line
    got = printed_numbers(idx, located, 21)
    assert got is not None
    assert got["r21"] is None and got["r12"] == 12 and got["r3"] == 3


def test_neighbouring_entries_holding_the_same_number_are_both_dropped() -> None:
    entries = [(f"[{n}] {_title(n)}", 50, 100 + 30 * n) for n in range(1, 21)]
    spec = [(t, x0, y0, k) for k, (t, x0, y0) in enumerate(entries)]
    spec.append(("Second sprocket study sharing the label.", 60, 100 + 30 * 7 + 10, 6))
    idx = _index([spec])
    located = [(f"r{k + 1}", _at(idx, f"p000-l{k:04d}")) for k in range(20)]
    located.append(("r21", _at(idx, "p000-l0020")))  # walks back to [7] as well
    got = printed_numbers(idx, located, 21)
    assert got is not None
    assert got["r7"] is None and got["r21"] is None
    assert got["r6"] == 6 and got["r8"] == 8


def test_stray_citation_on_an_earlier_page_does_not_take_the_entry_number() -> None:
    body = [("[18] as shown in the invented study of sprockets", 50, 100, 0),
            ("and further imaginary results.", 50, 110, 0)]
    entries = [(f"[{n}] {_title(n)}", 50, 50 + 25 * n) for n in range(1, 21)]
    idx, located = _bib(entries, extra_pages=[body])
    located.append(("r21", _at(idx, "p000-l0001")))
    got = printed_numbers(idx, located, 21)
    assert got is not None
    assert got["r18"] == 18 and got["r21"] is None


def test_mixed_forms_majority_wins() -> None:
    entries = [(f"[{n}] {_title(n)}", 50, 100 + 20 * n) for n in range(1, 11)]
    entries.append(("3. Imaginary wrapped line", 60, 330))
    idx, located = _bib(entries)
    got = printed_numbers(idx, located, 11)
    assert got is not None and got["r11"] is None and got["r3"] == 3


def test_below_ninety_percent_or_fewer_than_five_is_not_numbered() -> None:
    entries = [(f"[{n}] {_title(n)}", 50, 100 + 20 * n) for n in range(1, 9)]
    entries += [("Unlabelled entry of an invented author.", 50, 300 + 20 * k) for k in range(2)]
    idx, located = _bib(entries)
    assert printed_numbers(idx, located, 10) is None  # 8 of 10
    idx, located = _bib([(f"[{n}] {_title(n)}", 50, 100 + 20 * n) for n in range(1, 5)])
    assert printed_numbers(idx, located, 4) is None  # 4 < 5


def test_equal_form_counts_are_not_numbered() -> None:
    entries = [(f"[{n}] {_title(n)}", 50, 100 + 20 * n) for n in range(1, 6)]
    entries += [(f"{n}. {_title(n)}", 50, 300 + 20 * n) for n in range(6, 11)]
    idx, located = _bib(entries)
    assert printed_numbers(idx, located, 10) is None


def test_earliest_longest_run() -> None:
    assert _earliest_lis([2, 1]) == [0]
    assert _earliest_lis([1, 3, 2]) == [0, 1]
    assert _earliest_lis([5, 1, 2, 3, 4]) == [1, 2, 3, 4]
    assert _earliest_lis([]) == []


# ---------------------------------------------------------------- generate

def _gold(order: list[int]) -> GoldDoc:
    refs = [GoldReference(id=f"bib.bib{n}", index=i, label=f"[{i + 1}]",
                          raw=f"{_title(n)}.", title=_title(n), year="2020",
                          first_author_surname=None, fields_source="bbl")
            for i, n in enumerate(order)]
    return GoldDoc(paper_id="p", arxiv_id="0000.00000", html_source_url="u", title="Tiny",
                   authors=[], elements=[], tables=[], figures=[], footnotes=[],
                   equations=[], references=refs, citations=[], urls=[],
                   conversion_errors=0)


def _printed(fmt: str) -> PdfIndex:
    return _index([[(fmt.format(n=n, t=_title(n)), 50, 100 + 20 * n, n) for n in range(1, 7)]])


def _ref_tests(gold: GoldDoc, idx: PdfIndex) -> list[BenchTest]:
    al = align(gold, idx, paper_id="p", pdf_id="arxiv")
    tests, _ = generate(gold, idx, al, paper_id="p", pdf_id="arxiv", style="x", split="dev")
    return [t for t in tests if t.type == "reference"]


def test_html_order_differs_from_print_index_printed_follows_the_print() -> None:
    order = [4, 1, 6, 2, 5, 3]  # HTML order of the printed entries 1..6
    tests = _ref_tests(_gold(order), _printed("[{n}] {t}."))
    assert len(tests) == 6
    for t in tests:
        n = int(t.params["title"].split()[3])
        assert t.params["index"] == order.index(n)
        assert t.params["index_printed"] == n - 1
        # the id is the one without the param
        bare = {k: v for k, v in t.params.items() if k != "index_printed"}
        assert t.id == BenchTest.make_id("p", "arxiv", "reference", bare)


def test_unnumbered_bibliography_has_no_key_on_any_test() -> None:
    tests = _ref_tests(_gold([1, 2, 3, 4, 5, 6]), _printed("{t}."))
    assert len(tests) == 6
    assert all("index_printed" not in t.params for t in tests)


# ---------------------------------------------------------------- scorer

def _pred(index: int) -> Reference:
    return Reference(id="ref-000", index=index, label=None, block_ids=[], raw="x",
                     fields=RefFields(), field_spans={}, parse_source="none")


def test_scorer_index_printed_int_null_absent() -> None:
    p: dict[str, Any] = {"title": "x", "index": 4}
    assert _reference_subchecks(_pred(4), p)["index"] is True
    assert _reference_subchecks(_pred(4), {**p, "index_printed": 2})["index"] is False
    assert _reference_subchecks(_pred(2), {**p, "index_printed": 2})["index"] is True
    assert _reference_subchecks(_pred(4), {**p, "index_printed": None})["index"] is None


def test_test_id_equal_with_and_without_the_param() -> None:
    p = {"title": "Invented", "index": 3, "year": "2020", "first_author_surname": None}
    a = BenchTest.make("reference", p, paper_id="p", pdf_id="arxiv")
    b = BenchTest.make("reference", {**p, "index_printed": 7}, paper_id="p", pdf_id="arxiv")
    c = BenchTest.make("reference", {**p, "index_printed": None}, paper_id="p", pdf_id="arxiv")
    assert a.id == b.id == c.id
