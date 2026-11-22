"""Deterministic synthetic test PDFs with known ground truth (PyMuPDF only).

Every string, position, link and table cell of the generated PDFs is defined by
module-level constants below; ``SynthSpec`` is derived from those same
constants (nothing is typed twice).  Does not import ``paperparse``.

Conventions
-----------
* Text is drawn one line per call with ``pymupdf.TextWriter`` (real Unicode
  glyphs; ``insert_text`` cannot encode "∗" or "–" with the base-14 fonts).
  "∗" (U+2217) is not in Helvetica; MuPDF embeds a Noto fallback glyph for it,
  so the marker in the spec really is "∗".
* Inline superscripts use the tiny markup ``word^{1}``: the ``1`` is drawn
  smaller and raised, and the *text layer therefore contains ``word1``*.  The
  recorded ``flow`` strings keep that digit (``strip_markup``), because that is
  what a text-layer parser sees.
* ``SynthSpec.flow`` includes the author line and the e-mail line (both role
  ``author_info``).  Footnotes, captions, table cells and furniture are not in
  ``flow``.
* Page 0 draw order == reading order (header, front matter, left column, right
  column, footnotes, page number), so the unsorted text layer is in reading
  order.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

# --------------------------------------------------------------------------
# Geometry / typography constants
# --------------------------------------------------------------------------
PAGE_W, PAGE_H = 612.0, 792.0
MARGIN = 54.0
COL_L = (54.0, 297.0)
COL_R = (315.0, 558.0)
FULL = (54.0, 558.0)
COL_W = 243.0
BODY, LEAD = 9.0, 11.0
PARA_GAP = 4.0
SUP_SIZE, SUP_RISE = 6.0, 3.0
FN_SIZE = 7.0
FN_SUP_SIZE, FN_SUP_RISE = 5.0, 2.5
FN_RULE_Y, FN_Y = 700.0, 710.0
HEADER_Y, PAGENUM_Y = 36.0, 770.0

REG = pymupdf.Font("helv")
BOLD = pymupdf.Font("hebo")

FIXED_DATE = "D:20260101000000Z"
SUP_RE = re.compile(r"\^\{([^}]*)\}")

# --------------------------------------------------------------------------
# Text constants: two-column document
# --------------------------------------------------------------------------
MARK = "∗"  # "∗"
EN = "–"  # "–"

HEADER_TEXT = "Synthetic Conference 2026"
PAGE_NUMBERS = ["1", "2"]
TITLE = "A Synthetic Two-Column Paper for Parser Tests"
AUTHORS = ["Ada Example", "Bob Sample"]
AUTHOR_LINE = f"Ada Example{MARK}  Bob Sample"
EMAILS = ["ada@example.org", "bob.sample@example.org"]
EMAIL_LINE = "  ".join(EMAILS)

ABSTRACT_HEADING = "Abstract"
ABSTRACT = (
    "We present a small synthetic document that is generated at test time. Every string, "
    "position, link and table cell is known in code, so layout logic can be checked without "
    "real papers, network access or a language model. The document mimics a two-column "
    "conference paper with a figure and a table."
)

H_INTRO = "1 Introduction"
H_METHOD = "2 Method"
H_RESULTS = "3 Results"
H_REFS = "References"

INTRO_A = (
    "Parsing academic papers requires recovering the reading order of text that is laid out "
    "in columns, interrupted by figures and tables, and surrounded by running headers and "
    "footnotes. Earlier systems relied on simple heuristics and often mixed the columns "
    "together [1]. In this note we describe a controlled test document with known ground "
    "truth. Our simple baseline^{1} keeps every line in a fixed position, which makes the "
    "expected output easy to state. The same layout is rebuilt on demand so that tests stay "
    "deterministic and fast. Recent work on neural document models has shown strong results "
    "on clean inputs [2], but the failure cases remain hard to diagnose without a reference."
)
FN1_MARKER = "1"
FN1_TEXT = "This is the first footnote text."

INTRO_B_BEFORE = (
    "The design of the test document follows a few simple rules. Text is drawn line by line "
    "so that every line break is known exactly. One line ends with a hyphen, as happens "
    "inside the word that names the popular neural architecture called the"
)
HYPHEN_HEAD = "trans"  # line ends with "trans-", next line starts with "former"
INTRO_B_AFTER = (
    "former. A parser should fuse the two halves into one word and drop the hyphen, but it "
    "must keep the hyphen in genuine compounds such as state-of-the-art results. Numbers "
    "like 3.5 and abbreviations like e.g. must also survive the line joining step without "
    "any change to their characters."
)

INTRO_C_1 = (
    "Because the layout is fixed, a parser that reads the left column down to the bottom and "
    "then continues at the top of the right column must join the two fragments into a single "
    "paragraph. Without that step the reading order is silently broken, and later stages "
    "such as citation matching and section assembly receive text that stops in the middle of "
    "a sentence. Column breaks are common in real papers, and a robust parser must also "
    "cope with the case in which a hyphenated word or a citation marker sits exactly at the "
    "break. For that reason the fixture keeps the break inside an ordinary sentence, which "
    "is the simplest situation that still requires the join. Footnotes, captions and running "
    "headers must be kept out of the joined text, because they are drawn near the same "
    "columns but are not part of the paragraph. The test document therefore ends the left column with a paragraph that is "
    "cut right here at the bottom of the"
)
INTRO_C_2 = (
    "left column and carries on at the top of the right column. A correct parser returns "
    "this paragraph as one block of text with a single space between the two halves."
)

METHOD_P = (
    "The method is intentionally trivial. A script draws a fixed set of lines at fixed "
    "coordinates with a standard font, and the expected structure is written down next to "
    "the drawing code. Because both come from the same constants, the ground truth cannot "
    "drift away from the document. The paragraph you are reading is the last body paragraph "
    "of the first page."
)
FN2_TEXT_FULL = f"{MARK} Equal contribution."
FN2_TEXT = "Equal contribution."

RESULTS_P1 = (
    "Table 1 summarizes the results of three synthetic models on a toy benchmark. The base "
    "model reaches 27.3 BLEU with 65M parameters, while the big model improves by roughly "
    "one point at a much higher cost. Our model obtains the best score with only a small "
    "increase in size. Figure 1 shows a synthetic figure that spans both columns and "
    "separates the two text zones of this page into a top part and a bottom part."
)
RESULTS_P2 = (
    "Several observations follow from these numbers. First, the differences are small and "
    "have no statistical meaning, because the table is only a fixture for tests. Second, "
    "the parameter counts are listed so that a table extractor can be checked on cells "
    "that contain letters, digits and a unit suffix. Third, the caption of the table is "
    "placed above the rules, as is common in conference papers."
)

FIGURE_CAPTION = "Figure 1: A synthetic figure used for testing."
TABLE_CAPTION = "Table 1: Synthetic results."
TABLE_GRID = [
    ["Model", "BLEU", "Params"],
    ["Base", "27.3", "65M"],
    ["Big", "28.4", "213M"],
    ["Ours", "29.1", "70M"],
]
URL = "https://github.com/example/tools"
REFERENCES = [
    "[1] A. Author and B. Writer. A first cited paper title. In Proceedings of Something, 2019.",
    f"[2] C. Coder. Second paper about parsing. Journal of Tests, 12(3):45{EN}67, 2021.",
    f"[3] D. Dev. Tools for documents. arXiv:2001.01234, 2020. {URL}",
]

# Figure / table geometry (page 1)
FIG_RECT = (156.0, 250.0, 456.0, 370.0)  # 300 x 120, centered on the page
FIG_CAPTION_Y = 386.0
TOP_ZONE_Y0, TOP_ZONE_Y1 = 72.0, 240.0
BOT_ZONE_Y0, BOT_ZONE_Y1 = 398.0, 720.0
P1_TOP_Y = 80.0
P1_BOT_Y = 414.0
TABLE_RULE_X = (COL_R[0], COL_R[1])
TABLE_RULE_YS = (424.0, 442.0, 486.0)  # top, below header, bottom
TABLE_RULE_W = 0.6
TABLE_ROW_YS = (436.0, 454.0, 466.0, 478.0)  # baselines, row 0 = header
TABLE_COL_XS = (323.0, 420.0, 490.0)
TABLE_FONT_SIZE = 9.0
CAPTION_SIZE = 8.0
REF_SIZE, REF_LEAD, REF_GAP, REF_HANG = 8.0, 10.0, 3.0, 12.0

# Page 0 vertical constants
P0_TITLE_Y, P0_AUTHOR_Y, P0_EMAIL_Y = 82.0, 102.0, 116.0
P0_ABS_HEAD_Y, P0_ABS_Y = 146.0, 162.0
P0_COL_HEAD_Y = 214.0
P0_ZONE = (198.0, 720.0)
HEADING_GAP = 8.0
HEAD_SIZE = 11.0

# --------------------------------------------------------------------------
# Text constants: single-column document
# --------------------------------------------------------------------------
S_COL = (72.0, 540.0)
S_COL_W = S_COL[1] - S_COL[0]
S_TITLE = "A Single-Column Note on Fixed Layouts"
S_AUTHOR = "Ada Example"
S_H1 = "1 Introduction"
S_H2 = "1.1 Background"
S_P1 = (
    "This note is a one-page document with a single text column. It exists so that layout "
    "code can be tested on the simplest case: a title, an author, two headings, a few "
    "paragraphs, a display equation and one footnote. Every line is drawn at a known "
    "position and every string is recorded in the specification next to the drawing code."
)
S_P2 = (
    "The background is short. Mass and energy are related by a famous equation that is "
    "reproduced below as a centered display line with a right-aligned equation number. The "
    "exponent is drawn as a smaller raised glyph, which a parser must keep attached to the "
    "preceding symbol.^{1} Nothing else on this page is surprising or realistic."
)
S_EQUATION = "E = mc^{2}"
S_EQ_NUMBER = "(1)"
S_P3 = (
    "After the equation the text continues in a new paragraph. A well-behaved parser keeps "
    "the equation as its own block, does not merge it into either neighbouring paragraph, "
    "and reads the footnote at the bottom of the page as a footnote rather than as body "
    "text. The page number below is furniture and never belongs to the reading flow."
)
S_FN_MARKER = "1"
S_FN_TEXT = "A footnote on the single-column page."
S_TITLE_Y, S_AUTHOR_Y = 90.0, 110.0
S_H1_Y, S_BODY_Y = 150.0, 168.0
S_HEAD1_SIZE, S_HEAD2_SIZE = 12.0, 10.0
S_BODY_SIZE, S_LEAD = 10.0, 12.5


# --------------------------------------------------------------------------
# Spec
# --------------------------------------------------------------------------
Bbox = tuple[float, float, float, float]


@dataclass
class SynthSpec:
    path: Path
    n_pages: int
    title: str
    authors: list[str]
    emails: list[str]
    flow: list[str]
    roles: dict[str, str]
    headings: list[tuple[int, str, str]]
    furniture: list[str]
    footnotes: list[dict]
    figure_bbox: Bbox | None = None
    figure_page: int | None = None
    figure_caption: str = ""
    table_page: int | None = None
    table_bbox: Bbox | None = None
    table_caption: str = ""
    table_grid: list[list[str]] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    uri_links: list[str] = field(default_factory=list)
    columns: dict[int, list[tuple[float, float]]] = field(default_factory=dict)
    cross_column_pairs: list[tuple[str, str]] = field(default_factory=list)
    hyphen_cases: list[dict] = field(default_factory=list)


# --------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------
def strip_markup(s: str) -> str:
    """Text-layer form of a marked-up string (``baseline^{1}`` -> ``baseline1``)."""
    return SUP_RE.sub(lambda m: m.group(1), s)


def text_width(text: str, font: pymupdf.Font, size: float) -> float:
    return font.text_length(text, fontsize=size)


def _segments(line: str) -> list[tuple[str, bool]]:
    parts = SUP_RE.split(line)  # [normal, sup, normal, sup, ...]
    return [(p, i % 2 == 1) for i, p in enumerate(parts) if p != ""]


def line_width(
    line: str, font: pymupdf.Font, size: float, sup_size: float = SUP_SIZE
) -> float:
    return sum(
        text_width(t, font, sup_size if sup else size) for t, sup in _segments(line)
    )


def wrap(
    text: str,
    font: pymupdf.Font,
    size: float,
    width: float,
    first_width: float | None = None,
    rest_width: float | None = None,
    sup_size: float = SUP_SIZE,
) -> list[str]:
    """Greedy word wrap at single spaces; every returned line fits its width."""
    first_width = width if first_width is None else first_width
    rest_width = width if rest_width is None else rest_width
    lines: list[str] = []
    cur = ""
    for word in text.split(" "):
        limit = first_width if not lines else rest_width
        cand = word if not cur else f"{cur} {word}"
        if line_width(cand, font, size, sup_size) <= limit:
            cur = cand
        else:
            assert cur, f"word {word!r} wider than column"
            lines.append(cur)
            cur = word
            limit = rest_width
            assert line_width(cur, font, size, sup_size) <= limit
    lines.append(cur)
    return lines


def glyph_rect(x: float, y: float, w: float, size: float) -> pymupdf.Rect:
    """Tight rect around a text run with baseline ``y`` (cap height / descender)."""
    return pymupdf.Rect(x, y - 0.75 * size, x + w, y + 0.21 * size)


def draw_line(
    page: pymupdf.Page,
    x: float,
    y: float,
    line: str,
    font: pymupdf.Font,
    size: float,
    sup_size: float = SUP_SIZE,
    sup_rise: float = SUP_RISE,
) -> pymupdf.Rect:
    """Draw one line (segments left to right, in stream order); return its rect."""
    cx = x
    for seg, sup in _segments(line):
        sz = sup_size if sup else size
        tw = pymupdf.TextWriter(page.rect)
        tw.append((cx, y - (sup_rise if sup else 0.0)), seg, font=font, fontsize=sz)
        tw.write_text(page)
        cx += text_width(seg, font, sz)
    return glyph_rect(x, y, cx - x, size)


def put_lines(
    page: pymupdf.Page,
    x: float,
    y0: float,
    lines: list[str],
    font: pymupdf.Font,
    size: float,
    leading: float,
    *,
    first_indent: float = 0.0,
    rest_indent: float = 0.0,
    sup_size: float = SUP_SIZE,
    sup_rise: float = SUP_RISE,
) -> list[pymupdf.Rect]:
    """Draw ``lines`` top-down from baseline ``y0``; return each line's rect."""
    rects = []
    for i, line in enumerate(lines):
        dx = first_indent if i == 0 else rest_indent
        rects.append(
            draw_line(page, x + dx, y0 + i * leading, line, font, size, sup_size, sup_rise)
        )
    return rects


def put_aligned(
    page: pymupdf.Page,
    text: str,
    x0: float,
    x1: float,
    y: float,
    font: pymupdf.Font,
    size: float,
    align: str = "center",
    sup_size: float = SUP_SIZE,
    sup_rise: float = SUP_RISE,
) -> pymupdf.Rect:
    w = line_width(text, font, size, sup_size)
    x = {"left": x0, "right": x1 - w, "center": (x0 + x1 - w) / 2}[align]
    return draw_line(page, x, y, text, font, size, sup_size, sup_rise)


def token_rect(
    line: str, token: str, x: float, y: float, font: pymupdf.Font, size: float
) -> pymupdf.Rect:
    """Rect of ``token`` inside an unmarked line drawn at (x, y)."""
    assert "^{" not in line, "token_rect does not support markup lines"
    i = line.index(token)
    x0 = x + text_width(line[:i], font, size)
    return glyph_rect(x0, y, text_width(token, font, size), size)


def context_before(text: str, token: str, n: int = 3) -> str:
    """The ``n`` words before the first ``token`` in the text-layer form of ``text``."""
    clean = strip_markup(text)
    return " ".join(clean[: clean.index(token)].split()[-n:])


def make_png(w: int = 300, h: int = 120) -> bytes:
    img = Image.new("RGB", (w, h), (200, 220, 245))
    ImageDraw.Draw(img).line([(0, 0), (w - 1, h - 1)], fill=(180, 30, 30), width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _new_doc() -> pymupdf.Document:
    doc = pymupdf.open()
    doc.set_metadata(
        {
            "producer": "paperparse-synth",
            "creator": "paperparse-synth",
            "creationDate": FIXED_DATE,
            "modDate": FIXED_DATE,
        }
    )
    return doc


def _furniture(page: pymupdf.Page, with_header: bool) -> None:
    if with_header:
        put_aligned(page, HEADER_TEXT, 0, PAGE_W, HEADER_Y, REG, 8.0)


def _page_number(page: pymupdf.Page, text: str) -> None:
    put_aligned(page, text, 0, PAGE_W, PAGENUM_Y, REG, BODY)


def _save(doc: pymupdf.Document, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path), no_new_id=True)
    doc.close()


def _heading(page, x, y, text, size=HEAD_SIZE) -> pymupdf.Rect:
    return draw_line(page, x, y, text, BOLD, size)


# --------------------------------------------------------------------------
# Two-column document
# --------------------------------------------------------------------------
def make_two_column_pdf(path: Path) -> SynthSpec:
    path = Path(path)
    doc = _new_doc()
    links0: list[dict] = []

    # ---------------- page 0 ----------------
    p0 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _furniture(p0, True)
    put_aligned(p0, TITLE, 0, PAGE_W, P0_TITLE_Y, BOLD, 16.0)
    put_aligned(p0, AUTHOR_LINE, 0, PAGE_W, P0_AUTHOR_Y, REG, 10.0)
    put_aligned(p0, EMAIL_LINE, 0, PAGE_W, P0_EMAIL_Y, REG, 10.0)
    _heading(p0, FULL[0], P0_ABS_HEAD_Y, ABSTRACT_HEADING)
    abs_lines = wrap(ABSTRACT, REG, BODY, FULL[1] - FULL[0])
    assert len(abs_lines) == 3, abs_lines
    put_lines(p0, FULL[0], P0_ABS_Y, abs_lines, REG, BODY, LEAD)

    # left column
    xl = COL_L[0]
    _heading(p0, xl, P0_COL_HEAD_Y, H_INTRO)
    y = P0_COL_HEAD_Y + 16.0
    a_lines = wrap(INTRO_A, REG, BODY, COL_W)
    a_rects = put_lines(p0, xl, y, a_lines, REG, BODY, LEAD)
    a_y0 = y
    y += len(a_lines) * LEAD + PARA_GAP

    indent = 10.0
    b_head = wrap(
        f"{INTRO_B_BEFORE} {HYPHEN_HEAD}-", REG, BODY, COL_W, first_width=COL_W - indent
    )
    b_tail = wrap(INTRO_B_AFTER, REG, BODY, COL_W)
    assert b_head[-1].endswith(f"{HYPHEN_HEAD}-") and len(b_head[-1]) > len(HYPHEN_HEAD) + 1
    assert b_tail[0].startswith("former")
    b_lines = b_head + b_tail
    put_lines(p0, xl, y, b_lines, REG, BODY, LEAD, first_indent=indent)
    y += len(b_lines) * LEAD + PARA_GAP

    c1_lines = wrap(INTRO_C_1, REG, BODY, COL_W)
    put_lines(p0, xl, y, c1_lines, REG, BODY, LEAD)
    c1_last_y = y + (len(c1_lines) - 1) * LEAD
    assert 630.0 <= c1_last_y <= 645.0, c1_last_y  # column filled down to y ~ 640

    # right column
    xr = COL_R[0]
    c2_lines = wrap(INTRO_C_2, REG, BODY, COL_W)
    y = P0_COL_HEAD_Y  # continuation starts at the top of the column
    put_lines(p0, xr, y, c2_lines, REG, BODY, LEAD)
    y += len(c2_lines) * LEAD + HEADING_GAP + 4.0
    _heading(p0, xr, y, H_METHOD)
    y += 16.0
    m_lines = wrap(METHOD_P, REG, BODY, COL_W)
    put_lines(p0, xr, y, m_lines, REG, BODY, LEAD)
    assert len(a_lines) >= 6 and len(b_lines) >= 6 and len(m_lines) >= 6

    # footnotes (drawn after the body so the body text stays contiguous)
    p0.draw_line((xl, FN_RULE_Y), (xl + 40.0, FN_RULE_Y), width=0.5)
    draw_line(
        p0, xl, FN_Y, f"^{{{FN1_MARKER}}} {FN1_TEXT}", REG, FN_SIZE, FN_SUP_SIZE, FN_SUP_RISE
    )
    draw_line(p0, xr, FN_Y, FN2_TEXT_FULL, REG, FN_SIZE)
    _page_number(p0, PAGE_NUMBERS[0])

    # ---------------- page 1 ----------------
    p1 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _furniture(p1, True)
    _heading(p1, xl, P1_TOP_Y, H_RESULTS)
    r1_lines = wrap(RESULTS_P1, REG, BODY, COL_W)
    put_lines(p1, xl, P1_TOP_Y + 16.0, r1_lines, REG, BODY, LEAD)
    r2_lines = wrap(RESULTS_P2, REG, BODY, COL_W)
    put_lines(p1, xr, P1_TOP_Y, r2_lines, REG, BODY, LEAD)
    assert P1_TOP_Y + 16.0 + (len(r1_lines) - 1) * LEAD < TOP_ZONE_Y1
    assert P1_TOP_Y + (len(r2_lines) - 1) * LEAD < TOP_ZONE_Y1

    # full-width figure + caption
    p1.insert_image(pymupdf.Rect(*FIG_RECT), stream=make_png(), keep_proportion=False)
    put_aligned(p1, FIGURE_CAPTION, 0, PAGE_W, FIG_CAPTION_Y, REG, CAPTION_SIZE)

    # bottom-left: references with hanging indent
    _heading(p1, xl, P1_BOT_Y, H_REFS)
    y = P1_BOT_Y + 16.0
    ref_rects: list[list[pymupdf.Rect]] = []
    ref_lines: list[list[str]] = []
    for entry in REFERENCES:
        lines = wrap(entry, REG, REF_SIZE, COL_W, rest_width=COL_W - REF_HANG)
        assert len(lines) >= 2, entry
        assert " ".join(lines) == entry
        rects = put_lines(p1, xl, y, lines, REG, REF_SIZE, REF_LEAD, rest_indent=REF_HANG)
        ref_rects.append(rects)
        ref_lines.append(lines)
        y += len(lines) * REF_LEAD + REF_GAP
    ref_first_y0 = [r[0].y0 for r in ref_rects]

    # bottom-right: table caption + booktabs table
    draw_line(p1, xr, P1_BOT_Y, TABLE_CAPTION, REG, CAPTION_SIZE)
    for ry in TABLE_RULE_YS:
        p1.draw_line((TABLE_RULE_X[0], ry), (TABLE_RULE_X[1], ry), width=TABLE_RULE_W)
    for r, row in enumerate(TABLE_GRID):
        for c, cell in enumerate(row):
            draw_line(
                p1,
                TABLE_COL_XS[c],
                TABLE_ROW_YS[r],
                cell,
                BOLD if r == 0 else REG,
                TABLE_FONT_SIZE,
            )
    _page_number(p1, PAGE_NUMBERS[1])

    # ---------------- links (page 0 -> references on page 1; URI on page 1) ----------------
    cite_specs: list[dict] = []
    for idx, tok in enumerate(["[1]", "[2]"]):
        li = next(i for i, ln in enumerate(a_lines) if tok in ln)
        rect = token_rect(a_lines[li], tok, xl, a_y0 + li * LEAD, REG, BODY)
        links0.append(
            {
                "kind": pymupdf.LINK_GOTO,
                "from": rect,
                "page": 1,
                "to": pymupdf.Point(xl, ref_first_y0[idx]),
            }
        )
        cite_specs.append(
            {
                "text": tok,
                "page": 0,
                "ref_index": idx,
                "context_before": context_before(INTRO_A, tok),
            }
        )
    page0 = doc.load_page(0)
    for lk in links0:
        page0.insert_link(lk)

    ref3_lines = ref_lines[2]
    li = next(i for i, ln in enumerate(ref3_lines) if URL in ln)
    y_url = ref_rects[2][li].y1 - 0.21 * REF_SIZE  # baseline of that line
    x_url = xl + (REF_HANG if li > 0 else 0.0)
    url_rect = token_rect(ref3_lines[li], URL, x_url, y_url, REG, REF_SIZE)
    doc.load_page(1).insert_link({"kind": pymupdf.LINK_URI, "from": url_rect, "uri": URL})

    doc.set_toc(
        [
            [1, "Introduction", 1],
            [1, "Method", 1],
            [1, "Results", 2],
            [1, "References", 2],
        ]
    )
    _save(doc, path)

    # ---------------- spec (derived from the same constants) ----------------
    intro_b = INTRO_B_BEFORE + " " + HYPHEN_HEAD + INTRO_B_AFTER
    intro_c = INTRO_C_1 + " " + INTRO_C_2
    flow = [
        TITLE,
        AUTHOR_LINE,
        EMAIL_LINE,
        ABSTRACT_HEADING,
        ABSTRACT,
        H_INTRO,
        strip_markup(INTRO_A),
        intro_b,
        intro_c,
        H_METHOD,
        METHOD_P,
        H_RESULTS,
        RESULTS_P1,
        RESULTS_P2,
        H_REFS,
        *REFERENCES,
    ]
    fn1_block = f"{FN1_MARKER} {FN1_TEXT}"
    roles: dict[str, str] = {
        TITLE: "title",
        AUTHOR_LINE: "author_info",
        EMAIL_LINE: "author_info",
        ABSTRACT_HEADING: "heading",
        ABSTRACT: "abstract",
        H_INTRO: "heading",
        strip_markup(INTRO_A): "paragraph",
        intro_b: "paragraph",
        intro_c: "paragraph",
        H_METHOD: "heading",
        METHOD_P: "paragraph",
        H_RESULTS: "heading",
        RESULTS_P1: "paragraph",
        RESULTS_P2: "paragraph",
        H_REFS: "heading",
        FIGURE_CAPTION: "figure_caption",
        TABLE_CAPTION: "table_caption",
        fn1_block: "footnote",
        FN2_TEXT_FULL: "footnote",
        HEADER_TEXT: "page_header",
    }
    for r in REFERENCES:
        roles[r] = "reference_entry"
    for pn in PAGE_NUMBERS:
        roles[pn] = "page_number"

    table_bbox = (
        TABLE_RULE_X[0],
        TABLE_RULE_YS[0],
        TABLE_RULE_X[1],
        TABLE_RULE_YS[-1],
    )
    return SynthSpec(
        path=path,
        n_pages=2,
        title=TITLE,
        authors=list(AUTHORS),
        emails=list(EMAILS),
        flow=flow,
        roles=roles,
        headings=[
            (1, "", ABSTRACT_HEADING),
            (1, "1", "Introduction"),
            (1, "2", "Method"),
            (1, "3", "Results"),
            (1, "", "References"),
        ],
        furniture=[HEADER_TEXT, *PAGE_NUMBERS],
        footnotes=[
            {
                "marker": FN1_MARKER,
                "text": FN1_TEXT,
                "page": 0,
                "ref_context": context_before(INTRO_A, FN1_MARKER + " keeps"),
            },
            {
                "marker": MARK,
                "text": FN2_TEXT,
                "page": 0,
                "ref_context": context_before(AUTHOR_LINE, MARK),
            },
        ],
        figure_bbox=FIG_RECT,
        figure_page=1,
        figure_caption=FIGURE_CAPTION,
        table_page=1,
        table_bbox=table_bbox,
        table_caption=TABLE_CAPTION,
        table_grid=[list(r) for r in TABLE_GRID],
        references=list(REFERENCES),
        citations=cite_specs,
        uri_links=[URL],
        columns={0: [COL_L, COL_R], 1: [COL_L, COL_R]},
        cross_column_pairs=[(c1_lines[-1], c2_lines[0])],
        hyphen_cases=[
            {
                "fused": HYPHEN_HEAD + "former",
                "page": 0,
                "line_end": HYPHEN_HEAD + "-",
                "line_start": "former",
            }
        ],
    )


# Two-column zones (page -> [(y0, y1)]) used for column-overlap checks.
TWO_COL_ZONES: dict[int, list[tuple[float, float]]] = {
    0: [P0_ZONE],
    1: [(TOP_ZONE_Y0, TOP_ZONE_Y1), (BOT_ZONE_Y0, BOT_ZONE_Y1)],
}


# --------------------------------------------------------------------------
# Single-column document
# --------------------------------------------------------------------------
def make_single_column_pdf(path: Path) -> SynthSpec:
    path = Path(path)
    doc = _new_doc()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    x0, x1 = S_COL
    put_aligned(page, S_TITLE, 0, PAGE_W, S_TITLE_Y, BOLD, 16.0)
    put_aligned(page, S_AUTHOR, 0, PAGE_W, S_AUTHOR_Y, REG, 10.0)

    def para(y: float, text: str) -> float:
        lines = wrap(text, REG, S_BODY_SIZE, S_COL_W)
        assert len(lines) >= 4, text
        put_lines(page, x0, y, lines, REG, S_BODY_SIZE, S_LEAD)
        return y + len(lines) * S_LEAD

    _heading(page, x0, S_H1_Y, S_H1, S_HEAD1_SIZE)
    y = para(S_BODY_Y, S_P1) + 8.0
    _heading(page, x0, y, S_H2, S_HEAD2_SIZE)
    y = para(y + 15.0, S_P2) + 6.0
    eq_y = y + 8.0
    put_aligned(page, S_EQUATION, x0, x1, eq_y, REG, 11.0, "center")
    put_aligned(page, S_EQ_NUMBER, x0, x1, eq_y, REG, 11.0, "right")
    y = para(eq_y + 22.0, S_P3)
    assert y < FN_RULE_Y - 10

    page.draw_line((x0, FN_RULE_Y), (x0 + 40.0, FN_RULE_Y), width=0.5)
    draw_line(
        page,
        x0,
        FN_Y,
        f"^{{{S_FN_MARKER}}} {S_FN_TEXT}",
        REG,
        FN_SIZE,
        FN_SUP_SIZE,
        FN_SUP_RISE,
    )
    _page_number(page, "1")
    _save(doc, path)

    equation = f"{strip_markup(S_EQUATION)} {S_EQ_NUMBER}"
    fn_block = f"{S_FN_MARKER} {S_FN_TEXT}"
    flow = [
        S_TITLE,
        S_AUTHOR,
        S_H1,
        strip_markup(S_P1),
        S_H2,
        strip_markup(S_P2),
        equation,
        S_P3,
    ]
    roles = {
        S_TITLE: "title",
        S_AUTHOR: "author_info",
        S_H1: "heading",
        strip_markup(S_P1): "paragraph",
        S_H2: "heading",
        strip_markup(S_P2): "paragraph",
        equation: "equation",
        S_P3: "paragraph",
        fn_block: "footnote",
        "1": "page_number",
    }
    return SynthSpec(
        path=path,
        n_pages=1,
        title=S_TITLE,
        authors=[S_AUTHOR],
        emails=[],
        flow=flow,
        roles=roles,
        headings=[(1, "1", "Introduction"), (2, "1.1", "Background")],
        furniture=["1"],
        footnotes=[
            {
                "marker": S_FN_MARKER,
                "text": S_FN_TEXT,
                "page": 0,
                "ref_context": context_before(S_P2, S_FN_MARKER + " Nothing"),
            }
        ],
        columns={0: [S_COL]},
    )
