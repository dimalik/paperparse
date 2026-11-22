"""Rule-based block roles (package 17, DESIGN §6.4, §20 P4′/P7, §30).

`classify_blocks(ctx)` gives every block of `ctx.doc` a role guess, a confidence
(`role_conf`), `role_source="rules"` and, for headings, a `level`.  These roles are a
prior for the VLM page-layout stage and the no-LLM fallback, not the authority.
Order of operations (first assignment wins):

1. furniture: watermark (arXiv stamp), page numbers, recurring page headers/footers,
   first-page venue/copyright footers;
2. captions (`caption_kind`, the one caption recognizer, also used by segmentation);
3. rotated text that is not a stamp gets no rule role (`unknown`, conf None);
4. front matter and headings: TOC-matched headings, numbered headings, common section
   titles; title; author_info; abstract;
5. reference section (blocks after a References/Bibliography heading, up to the next
   heading);
6. footnotes;
7. display equations (`math_share` >= `equation_math_share`, few lines);
8. list items; 9. paragraphs.

Only deterministic facts get a confidence >= 0.9 (DESIGN §20 P7): the arXiv stamp,
page numbers, headers/footers found by cross-page recurrence, captions recognised by
`caption_kind`, TOC-matched headings.  Every other guess is <= 0.6.  Every threshold
is a field of `ctx.config.layout` (`config.LayoutConfig`); the pure helpers take an
optional `cfg` (default: the generic defaults).  No rule exists for one document.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence

from paperparse import textnorm
from paperparse.config import LayoutConfig
from paperparse.context import ParseContext
from paperparse.geometry import h_overlap
from paperparse.layout.columns import body_font_size, is_horizontal, line_size
from paperparse.model import BBox, Block, Document
from paperparse.pdf.atoms import DocAtoms, Line, PageAtoms, RuleLine

__all__ = [
    "classify_blocks", "furniture_key", "furniture_keys", "is_page_number", "caption_kind",
    "heading_parts", "match_toc", "footnote_score", "is_footnote_rule", "math_share",
    "equation_scores", "is_reference_title", "KNOWN_TITLES",
]

_DEFAULT_CFG = LayoutConfig()


def _c(cfg: LayoutConfig | None) -> LayoutConfig:
    return _DEFAULT_CFG if cfg is None else cfg


# ---------------------------------------------------------------- regexes
ARXIV_STAMP_RE = re.compile(r"arXiv:\d{4}\.\d{4,5}(v\d+)?\s+\[")
PAGE_NUM_RE = re.compile(r"^(?:\d{1,4}|[ivxlc]+|[IVXLC]+|page\s+\d{1,4}(?:\s+of\s+\d{1,4})?"
                         r"|\d{1,4}\s+of\s+\d{1,4}|[-–—]\s*\d{1,4}\s*[-–—])$", re.I)
CONF_FOOTER_RE = re.compile(r"(?i)(conference on|proceedings of|©|copyright|"
                            r"preprint\. under review|workshop on|symposium on)")
# caption start: keyword, whitespace, id (longest of three forms), delimiter
_CAPTION_WORD_RE = re.compile(r"(?i)(figure|fig\.|table|algorithm|listing)\s+")
_CAPTION_ID_RES = (re.compile(r"\d+(?:\.\d+)*[a-z]?"),
                   re.compile(r"[A-Z]\.?\d+(?:\.\d+)*"),
                   re.compile(r"[IVXLC]+"))
_CAPTION_DELIM_RE = re.compile(r"[:.](?:\s|$)")
_CAPTION_WORDS = {"figure": ("figure", "Figure"), "fig.": ("figure", "Figure"),
                  "table": ("table", "Table"), "algorithm": ("algorithm", "Algorithm"),
                  "listing": ("algorithm", "Listing")}
HEADING_NUM_RE = re.compile(
    r"^(?P<num>\d{1,2}(?:\.\d{1,2})*\.?|[A-Z](?:\.\d{1,2})+\.?|[A-Z]\.|[IVX]{1,5}\.)\s+(?P<title>\S.*)$",
    re.S)
HEADING_LETTER_RE = re.compile(r"^(?P<num>[A-Z])\s+(?P<title>[A-Z]\S*.*)$", re.S)
KNOWN_TITLES = (
    "abstract", "introduction", "related work", "related works", "background",
    "conclusion", "conclusions", "conclusion and future work", "conclusions and future work",
    "discussion", "acknowledgments", "acknowledgements", "acknowledgment", "acknowledgement",
    "references", "bibliography", "appendix", "appendices", "supplementary material",
    "limitations", "broader impact", "broader impacts", "ethics statement",
    "experiments", "results", "method", "methods", "methodology", "preliminaries",
    "future work", "summary",
)
REF_TITLE_RE = re.compile(r"^(?:\d+\.?\s+)?(references?|bibliography|literature cited|"
                          r"works cited|references and notes|cited literature)\s*$", re.I)
BULLET_RE = re.compile(r"^\s*(?:[•◦▪▫‣∙●○■□➢►▸⋄◆]|[-–—*](?=\s))")
ENUM_RE = re.compile(r"^\s*(?:\(?\d{1,2}[.)]|\(?[a-z][.)]|\(?(?:i|ii|iii|iv|v|vi|vii|viii|ix|x)[.)]"
                     r"|\[\d{1,2}\](?=\s+[A-Z]))\s+\S")
FN_MARKERS = "∗†‡§¶‖*"
_SUP_DIGITS = "⁰¹²³⁴⁵⁶⁷⁸⁹"


# ---------------------------------------------------------------- small helpers

def _cfg(ctx: ParseContext) -> LayoutConfig:
    return ctx.config.layout


def _lines(ctx: ParseContext, b: Block) -> list[Line]:
    return [ctx.line(lid) for lid in b.line_ids]


def _is_rotated(ctx: ParseContext, b: Block) -> bool:
    return any(not is_horizontal(ln, _cfg(ctx)) for ln in _lines(ctx, b))


def _yc(b: BBox) -> float:
    return (b[1] + b[3]) / 2


def _bold_share(ctx: ParseContext, b: Block) -> float:
    n = bold = 0
    for ln in _lines(ctx, b):
        for sp in ln.spans:
            k = sum(1 for c in sp.text if not c.isspace())
            n += k
            if sp.bold:
                bold += k
    return bold / n if n else 0.0


def _first_line_size(ctx: ParseContext, b: Block) -> float:
    return line_size(_lines(ctx, b)[0])


def _letters(s: str) -> int:
    return sum(1 for c in s if c.isalpha())


def _is_upper_text(s: str, c: LayoutConfig) -> bool:
    letters = [ch for ch in s if ch.isalpha()]
    return len(letters) >= c.upper_min_letters and all(ch.isupper() for ch in letters)


def _lenient(s: str) -> str:
    return textnorm.norm_match(s, "lenient")


# ---------------------------------------------------------------- furniture

def furniture_key(text: str) -> str:
    """Lenient-normalized text with digit runs replaced by '#' (recurrence key)."""
    return re.sub(r"\d+", "#", _lenient(text)).strip()


def _band(b: Block, page_h: float, frac: float, c: LayoutConfig) -> str | None:
    if page_h <= 0:
        return None
    if b.bbox[1] < frac * page_h and b.bbox[3] <= (frac + c.furn_band_slack) * page_h:
        return "top"
    if b.bbox[3] > (1 - frac) * page_h and b.bbox[1] >= (1 - frac - c.furn_band_slack) * page_h:
        return "bottom"
    return None


def in_graphic(page: PageAtoms, bbox: BBox, cfg: LayoutConfig | None = None) -> bool:
    """True when the centre of `bbox` lies inside an embedded image (not a background).

    Keeps text drawn inside raster figures out of the running-header recurrence count.
    """
    c = _c(cfg)
    cx, cy = (bbox[0] + bbox[2]) / 2, _yc(bbox)
    page_area = page.width * page.height
    for im in page.images:
        g = im.bbox
        if (g[2] - g[0]) * (g[3] - g[1]) >= c.background_frac * page_area:
            continue
        if g[0] <= cx <= g[2] and g[1] <= cy <= g[3]:
            return True
    return False


def furniture_keys(doc: Document, atoms: DocAtoms,
                   cfg: LayoutConfig | None = None) -> set[tuple[str, str]]:
    """(band, key) pairs of top/bottom-band text that recurs across pages.

    Recurring = on >= `recur_min_pages` pages or >= `recur_min_frac` of the pages (and
    always >= `recur_abs_min_pages`), checked over all pages, the odd pages and the even
    pages (running heads alternate).
    """
    c = _c(cfg)
    n_pages = len(atoms.pages)
    seen: dict[tuple[str, str], set[int]] = defaultdict(set)
    for b in doc.blocks:
        if len(b.line_ids) > c.furn_max_lines or in_graphic(atoms.pages[b.page], b.bbox, c):
            continue
        band = _band(b, atoms.pages[b.page].height, c.furn_band, c)
        if band is None:
            continue
        key = furniture_key(b.text)
        if not key or key == "#":
            continue
        seen[(band, key)].add(b.page)
    out: set[tuple[str, str]] = set()
    for k, pages in seen.items():
        for parity in (None, 0, 1):
            pool = [p for p in range(n_pages) if parity is None or p % 2 == parity]
            hits = [p for p in pages if parity is None or p % 2 == parity]
            if len(hits) >= c.recur_abs_min_pages and (
                    len(hits) >= c.recur_min_pages
                    or len(hits) >= c.recur_min_frac * max(len(pool), 1)):
                out.add(k)
                break
    return out


def is_page_number(b: Block, page_h: float, cfg: LayoutConfig | None = None) -> bool:
    """Lone page-number token ("12", "xii", "Page 3", "3 of 9") in the top/bottom band."""
    c = _c(cfg)
    if len(b.line_ids) != 1 or not PAGE_NUM_RE.match(b.text.strip()):
        return False
    yc = _yc(b.bbox)
    return yc <= c.number_band * page_h or yc >= (1 - c.number_band) * page_h


# ---------------------------------------------------------------- captions

def caption_kind(text: str) -> tuple[str, str, str] | None:
    """(kind, label, number) when `text` starts with a caption label, else None.

    The one caption recognizer (segmentation and role rules both use it).  At the
    start of the text: a keyword (Figure, Fig., Table, Algorithm, Listing; any letter
    case), whitespace, an id (the longest of `1`, `1.2`, `3a`; `A.1`, `A1`; `IV`) and a
    delimiter (`:` or `.` followed by whitespace or the end).  The delimiter may be
    missing only when the keyword is all capitals and the id is followed by whitespace
    or the end ("TABLE IV COMPARISON").  kind is figure | table | algorithm (Listing ->
    algorithm); label is the canonical keyword + " " + the id as printed.
    """
    t = text.lstrip()
    m = _CAPTION_WORD_RE.match(t)
    if m is None:
        return None
    word = m.group(1)
    pos = m.end()
    ids = [r.match(t, pos) for r in _CAPTION_ID_RES]
    best = max((x for x in ids if x is not None), key=lambda x: x.end(), default=None)
    if best is None:
        return None
    num = best.group(0)
    rest = t[best.end():]
    if not _CAPTION_DELIM_RE.match(rest):
        if not (word.isupper() and (rest == "" or rest[0].isspace())):
            return None
    kind, canon = _CAPTION_WORDS[word.lower()]
    return kind, f"{canon} {num}", num


# ---------------------------------------------------------------- headings

def heading_parts(text: str, allow_letter: bool = False,
                  cfg: LayoutConfig | None = None) -> tuple[str, str] | None:
    """(number, title) of a numbered heading text, else None.

    Numbers: "3", "3.", "3.2.1", "A.1", "A.", "IV.".  A bare letter ("A Title") is
    accepted only with `allow_letter` (appendices), because "A Study of ..." is
    otherwise a title.  The title must start with a letter (or quote/bracket) and
    contain at least `heading_min_letters` letters.
    """
    t = " ".join(text.split())
    m = HEADING_NUM_RE.match(t)
    if m is None and allow_letter:
        m = HEADING_LETTER_RE.match(t)
    if m is None:
        return None
    num = m.group("num").rstrip(".")
    title = m.group("title").strip()
    if not title or not (title[0].isalpha() or title[0] in "\"'“‘("):
        return None
    if _letters(title) < _c(cfg).heading_min_letters:
        return None
    return num, title


def heading_level(number: str) -> int:
    return len([p for p in number.split(".") if p])


def _strip_number(s: str) -> str:
    hp = heading_parts(s, allow_letter=True)
    return hp[1] if hp else s


def match_toc(block: Block, toc_entries_on_page: Sequence[tuple[int, str, int]],
              cfg: LayoutConfig | None = None) -> tuple[int, str, int] | None:
    """The TOC entry whose title equals the block text (lenient, with/without number)."""
    c = _c(cfg)
    if len(block.line_ids) > c.heading_max_lines or len(block.text) > c.toc_max_chars:
        return None
    t = _lenient(block.text)
    t_nonum = _lenient(_strip_number(block.text))
    for e in toc_entries_on_page:
        title = _lenient(e[1])
        if not title:
            continue
        if title in (t, t_nonum) or _lenient(_strip_number(e[1])) in (t, t_nonum):
            return e
    return None


def is_reference_title(text: str) -> bool:
    return bool(REF_TITLE_RE.match(" ".join(text.split()).rstrip(".:")))


def _known_title(text: str) -> bool:
    t = " ".join(text.split()).rstrip(".:").lower()
    t = re.sub(r"^(appendix|appendices)\b.*", "appendix", t)
    return t in KNOWN_TITLES


# ---------------------------------------------------------------- geometry context

def _body_size(ctx: ParseContext) -> float:
    if "rules.body" not in ctx.scratch:
        assert ctx.atoms is not None
        ctx.scratch["rules.body"] = body_font_size(ctx.atoms, _cfg(ctx))
    return ctx.scratch["rules.body"]


def _body_lines(ctx: ParseContext, page: int, body: float) -> list[Line]:
    """Horizontal body-size lines of a page, outside the page-number bands."""
    c = _cfg(ctx)
    cache = ctx.scratch.setdefault("rules.body_lines", {})
    if page not in cache:
        pa = ctx.atoms.pages[page]  # type: ignore[union-attr]
        h = pa.height
        cache[page] = [ln for ln in pa.lines
                       if is_horizontal(ln, c) and abs(line_size(ln) - body) <= c.body_size_tol
                       and len(ln.text.strip()) >= c.body_line_min_chars
                       and c.number_band * h < _yc(ln.bbox) < (1 - c.number_band) * h]
    return cache[page]


def _column_box(ctx: ParseContext, b: Block) -> BBox:
    """The column of `b` (its zone's column, else the x-range of the page's body text)."""
    assert ctx.doc is not None and ctx.atoms is not None
    tol = _cfg(ctx).zone_tol
    cx, cy = (b.bbox[0] + b.bbox[2]) / 2, _yc(b.bbox)
    for z in ctx.doc.pages[b.page].zones:
        if z.bbox[1] - tol <= cy <= z.bbox[3] + tol and z.bbox[0] - tol <= cx <= z.bbox[2] + tol:
            if b.column is not None and 0 <= b.column < len(z.columns):
                return z.columns[b.column]
            for col in z.columns:
                if col[0] - tol <= cx <= col[2] + tol:
                    return col
            return z.bbox
    pa = ctx.atoms.pages[b.page]
    xs = [ln.bbox for ln in _body_lines(ctx, b.page, _body_size(ctx))]
    if xs:
        return (min(x[0] for x in xs), b.bbox[1], max(x[2] for x in xs), b.bbox[3])
    return (0.0, 0.0, pa.width, pa.height)


# ---------------------------------------------------------------- footnotes

def _starts_with_marker(ctx: ParseContext, b: Block) -> bool:
    lines = _lines(ctx, b)
    spans = [sp for sp in lines[0].spans if sp.text.strip()]
    if not spans:
        return False
    first = spans[0]
    t = b.text.lstrip()
    if not t:
        return False
    if (first.superscript or first.size < _cfg(ctx).fn_marker_size_frac * line_size(lines[0])) and (
            first.text.strip()[0].isalnum() or first.text.strip()[0] in FN_MARKERS):
        return True
    if t[0] in FN_MARKERS or t[0] in _SUP_DIGITS:
        return True
    return bool(re.match(r"^\d{1,2}\s*[A-Za-z(]", t))


def is_footnote_rule(ctx: ParseContext, block: Block, r: RuleLine) -> bool:
    """`r` (a RuleLine) is a footnote separator for `block`.

    A short horizontal rule (< `fn_rule_max_frac` of the column width) just above the
    block (within `fn_rule_gap` x body + `fn_rule_slack`), with at least
    `fn_rule_min_overlap` of its length inside the block's column (inside the block
    itself when the block has no column).
    """
    c = _cfg(ctx)
    if not r.horizontal:
        return False
    body = _body_size(ctx)
    col = _column_box(ctx, block) if block.column is not None else block.bbox
    col_w = max(col[2] - col[0], 1.0)
    length = r.x1 - r.x0
    if length >= c.fn_rule_max_frac * col_w:
        return False
    if not 0 <= block.bbox[1] - r.y0 <= c.fn_rule_gap * body + c.fn_rule_slack:
        return False
    inside = min(r.x1, col[2]) - max(r.x0, col[0])
    return inside >= c.fn_rule_min_overlap * max(length, 0.0) and inside > 0


def footnote_score(block: Block, ctx: ParseContext) -> float:
    """0..1 evidence that `block` is a footnote body (§6.4 rule 10).

    Requires a font >= `footnote_size_delta` smaller than the body and a position below
    the last body-size line of its column (lines that overlap it horizontally).  A
    leading marker (superscript, ∗†‡§¶‖*, or "12 Text") and a footnote separator
    (`is_footnote_rule`) above give `fn_score_marker_rule`, the marker alone
    `fn_score_marker`, the separator alone `fn_score_rule`.
    """
    assert ctx.atoms is not None
    c = _cfg(ctx)
    body = _body_size(ctx)
    if block.font.size > body - c.footnote_size_delta or _is_rotated(ctx, block):
        return 0.0
    tol = c.edge_tol
    above = [ln for ln in _body_lines(ctx, block.page, body)
             if ln.bbox[3] <= block.bbox[1] + tol and h_overlap(ln.bbox, block.bbox) > 0]
    below = [ln for ln in _body_lines(ctx, block.page, body)
             if ln.bbox[1] >= block.bbox[1] - tol and h_overlap(ln.bbox, block.bbox) > 0
             and ln.id not in block.line_ids]
    if not above or below:
        return 0.0
    page = ctx.atoms.pages[block.page]
    rule = any(is_footnote_rule(ctx, block, r) for r in page.rules)
    if _starts_with_marker(ctx, block):
        return c.fn_score_marker_rule if rule else c.fn_score_marker
    return c.fn_score_rule if rule else 0.0


# ---------------------------------------------------------------- math

def _is_greek(ch: str) -> bool:
    return "Ͱ" <= ch <= "Ͽ" or "ἀ" <= ch <= "῿" or ch in "ϵϑϕϖ"


def math_share(block: Block, ctx: ParseContext) -> float:
    """Share of the non-space chars of `block` that are math.

    A char is math when its span is a math font (`Span.math_font`) or a super-/
    subscript, when it is a Greek letter, or when its Unicode category is Sm.
    """
    math = total = 0
    for ln in _lines(ctx, block):
        for sp in ln.spans:
            span_math = sp.math_font or sp.superscript or sp.subscript
            for ch in sp.text:
                if ch.isspace():
                    continue
                total += 1
                if span_math or _is_greek(ch) or unicodedata.category(ch) == "Sm":
                    math += 1
    return math / total if total else 0.0


def equation_scores(ctx: ParseContext) -> dict[str, float]:
    """`math_share` of every block (hint for the VLM page-layout stage)."""
    assert ctx.doc is not None
    return {b.id: round(math_share(b, ctx), 3) for b in ctx.doc.blocks}


def _prose_like(ctx: ParseContext, b: Block) -> bool:
    c = _cfg(ctx)
    if len(b.line_ids) < c.prose_min_lines:
        return False
    avg = sum(len(r) for r in b.raw_lines) / len(b.raw_lines)
    return avg >= c.prose_min_avg_chars and abs(b.font.size - _body_size(ctx)) <= c.prose_size_tol


# ---------------------------------------------------------------- the classifier

def _set(b: Block, role: str, conf: float, level: int | None = None) -> None:
    b.role = role  # type: ignore[assignment]
    b.role_conf = round(conf, 3)
    b.role_source = "rules"
    b.level = level if role == "heading" else None


def _ordered(ctx: ParseContext) -> list[Block]:
    assert ctx.doc is not None
    out = []
    for p in sorted(ctx.rule_order):
        out.extend(ctx.doc.block(bid) for bid in ctx.rule_order[p])
    seen = {b.id for b in out}
    out.extend(b for b in ctx.doc.blocks if b.id not in seen)
    return out


def _heading_font(ctx: ParseContext, b: Block) -> bool:
    c = _cfg(ctx)
    body = _body_size(ctx)
    return (_bold_share(ctx, b) >= c.bold_share or b.font.size >= body + c.heading_size_delta
            or _is_upper_text(b.text, c))


def _heading_shape(b: Block, c: LayoutConfig) -> bool:
    t = b.text.strip()
    if not t or len(b.line_ids) > c.heading_max_lines or len(t) > c.heading_max_chars:
        return False
    if t.endswith(("-", ",", ";")):  # a hyphenated / run-on lead continues below
        return False
    if t.endswith(".") and not re.match(r"^[\dA-Z.]+\.?$", t):
        # "3." alone or "A." alone is fine; a sentence end is not
        hp = heading_parts(t, allow_letter=True)
        if hp is None or hp[1].endswith("."):
            return False
    return _letters(t) >= c.heading_min_letters


def classify_blocks(ctx: ParseContext) -> None:
    """Set role / role_conf / role_source="rules" / level on every block."""
    doc, atoms = ctx.doc, ctx.atoms
    assert doc is not None and atoms is not None
    c = _cfg(ctx)
    ctx.scratch.pop("rules.body", None)
    ctx.scratch.pop("rules.body_lines", None)
    for b in doc.blocks:
        b.role, b.role_conf, b.role_source, b.level = "unknown", None, "rules", None
    S = _set
    body = _body_size(ctx)
    order = _ordered(ctx)
    page_h = {p.index: p.height for p in atoms.pages}
    rotated = {b.id for b in order if _is_rotated(ctx, b)}

    def free(b: Block) -> bool:
        # rotated text that is not a stamp keeps no rule role (left to the VLM)
        return b.role == "unknown" and b.id not in rotated

    # 1. furniture ------------------------------------------------------------
    fkeys = furniture_keys(doc, atoms, c)
    for b in order:
        h = page_h[b.page]
        if ARXIV_STAMP_RE.search(b.text):
            if (b.id in rotated or _band(b, h, c.furn_band, c)
                    or len(b.line_ids) <= c.stamp_max_lines and b.column is None):
                S(b, "watermark", c.c_protect)
                continue
        if is_page_number(b, h, c):
            S(b, "page_number", c.c_protect)
            continue
        band = _band(b, h, c.furn_band, c)
        if (band and len(b.line_ids) <= c.furn_max_lines
                and (band, furniture_key(b.text)) in fkeys
                and not in_graphic(atoms.pages[b.page], b.bbox, c)):
            S(b, "page_header" if band == "top" else "page_footer", c.c_recur)
            continue
        if (b.page == 0 and b.bbox[1] >= (1 - c.footer_p0_band) * h
                and CONF_FOOTER_RE.search(b.text) and len(b.line_ids) <= c.footer_p0_max_lines):
            S(b, "page_footer", c.c_footer_p0)
            continue

    # 2. captions --------------------------------------------------------------
    for b in order:
        if not free(b):
            continue
        ck = caption_kind(b.text)
        if ck is None:
            continue
        S(b, {"figure": "figure_caption", "table": "table_caption"}.get(ck[0], "algorithm"),
          c.c_protect)

    # 3. rotated text that is not a stamp: no rule role (see `free`) ------------

    # 4a. headings: TOC match (one best block per entry) ------------------------
    for e in atoms.toc:
        if e[2] < 0:
            continue
        best: tuple[tuple, Block] | None = None
        for pg in (e[2], e[2] - 1, e[2] + 1):
            for b in order:
                if b.page != pg or not free(b):
                    continue
                if match_toc(b, [e], c) is None:
                    continue
                hp = heading_parts(b.text, allow_letter=True)
                key = (pg == e[2], hp is not None, _heading_font(ctx, b), -b.bbox[1])
                if best is None or key > best[0]:
                    best = (key, b)
            if best is not None:
                break
        if best is not None:
            S(best[1], "heading", c.c_protect, level=e[0])

    # 4b. numbered / known-title headings ----------------------------------------
    ref_seen = False
    for b in order:
        if b.role == "heading" and is_reference_title(_strip_number(b.text)):
            ref_seen = True
        if not free(b) or not _heading_shape(b, c):
            continue
        if not _heading_font(ctx, b):
            continue
        hp = heading_parts(b.text, allow_letter=ref_seen)
        # near the top of the first page a letter "number" is an initial ("J. Smith")
        if hp is not None and not (b.page == 0 and _yc(b.bbox) < c.p0_top_frac * page_h[0]
                                   and "." not in hp[0] and not hp[0].isdigit()):
            S(b, "heading", c.c_numbered, level=heading_level(hp[0]))
            if is_reference_title(hp[1]):
                ref_seen = True
            continue
        if _known_title(b.text):
            S(b, "heading", c.c_known, level=1)
            if is_reference_title(b.text):
                ref_seen = True

    # 4c. title (page 0) ----------------------------------------------------------
    p0 = [b for b in order if b.page == 0]
    title_blocks: list[Block] = []
    if p0:
        h0 = page_h[0]
        first_head_y = min((b.bbox[1] for b in p0 if b.role == "heading"), default=h0)
        cands = [b for b in p0 if free(b) and b.bbox[1] < c.title_band * h0
                 and b.bbox[1] < first_head_y and _letters(b.text) >= c.title_min_letters]
        if cands:
            top = max(_first_line_size(ctx, b) for b in cands)
            if top >= body + c.title_size_delta or len(cands) == 1:
                tb = sorted((b for b in cands if _first_line_size(ctx, b) >= top - c.title_size_tol),
                            key=lambda b: b.bbox[1])
                title_blocks = [tb[0]]
                for b in tb[1:c.title_max_blocks]:
                    if b.bbox[1] - title_blocks[-1].bbox[3] <= c.title_gap * top:
                        title_blocks.append(b)
                    else:
                        break
                for b in title_blocks:
                    S(b, "title", c.c_title)

    title_bottom = max((b.bbox[3] for b in title_blocks), default=0.0)
    abstract_head = next((b for b in p0 if b.role == "heading"
                          and _lenient(b.text).rstrip(".:") == "abstract"), None)

    # 4e. author_info / abstract (page 0) -------------------------------------------
    if p0:
        h0 = page_h[0]
        heads = [b for b in p0 if b.role == "heading"]
        abstract_run = next((b for b in p0 if free(b)
                             and re.match(r"(?i)^abstract\s*[-—–.:]", b.text.strip())), None)
        stop_y = min([b.bbox[1] for b in heads]
                     + ([abstract_run.bbox[1]] if abstract_run else [])
                     + [h0])
        if stop_y >= h0 and title_blocks:
            # no abstract / heading: authors end at the first prose paragraph
            prose = [b for b in p0 if free(b) and b.bbox[1] > title_bottom and _prose_like(ctx, b)]
            stop_y = min((b.bbox[1] for b in prose), default=c.author_max_frac * h0)
        if title_blocks:
            for b in p0:
                if (free(b) and title_bottom - c.edge_tol <= b.bbox[1]
                        and b.bbox[3] <= stop_y + c.edge_tol):
                    S(b, "author_info", c.c_author)
        if abstract_run is not None and free(abstract_run):
            S(abstract_run, "abstract", c.c_abstract)
        if abstract_head is not None:
            idx = order.index(abstract_head)
            size0: float | None = None
            for b in order[idx + 1:]:
                if b.page != 0 or b.role == "heading":
                    break
                if not free(b):
                    continue
                if footnote_score(b, ctx) >= c.footnote_min_score:
                    continue
                if size0 is None:
                    size0 = b.font.size
                elif abs(b.font.size - size0) > c.abstract_size_tol:
                    break
                S(b, "abstract", c.c_abstract)

    # 5. reference section: every free block up to the next heading ----------------
    in_refs = False
    for b in order:
        if b.role == "heading":
            in_refs = is_reference_title(_strip_number(b.text))
            continue
        if in_refs and free(b):
            S(b, "reference_entry", c.c_ref)

    # 6. footnotes ---------------------------------------------------------------------
    prev_fn: dict[tuple[int, int | None], Block] = {}
    for b in order:
        if not free(b):
            continue
        sc = footnote_score(b, ctx)
        key = (b.page, b.column)
        if sc >= c.footnote_min_score:
            S(b, "footnote", c.c_footnote)
            prev_fn[key] = b
        elif key in prev_fn and b.font.size <= body - c.footnote_size_delta:
            p = prev_fn[key]
            if b.bbox[1] >= p.bbox[1] and b.bbox[1] - p.bbox[3] <= c.fn_follow_gap * body and not any(
                    ln.bbox[1] >= b.bbox[1] - c.edge_tol and h_overlap(ln.bbox, b.bbox) > 0
                    for ln in _body_lines(ctx, b.page, body)):
                S(b, "footnote", c.c_footnote)
                prev_fn[key] = b

    # 7–9. equation / list item / paragraph --------------------------------------------
    for b in order:
        if not free(b):
            continue
        if (len(b.line_ids) <= c.equation_max_lines
                and math_share(b, ctx) >= c.equation_math_share):
            S(b, "equation", c.c_eq)
        elif BULLET_RE.match(b.text) or ENUM_RE.match(b.text):
            S(b, "list_item", c.c_list)
        else:
            S(b, "paragraph", c.c_para)


def role_histogram(doc: Document) -> dict[str, int]:
    return dict(sorted(Counter(b.role for b in doc.blocks).items()))
