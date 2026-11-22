"""Locate gold strings in a PDF's text layer (DESIGN §16.5).

Independent of the pipeline's layout code: uses only ``pdf.extract`` atoms,
``textnorm.squash`` and ``geometry``. Matching is done on squash forms on both
sides (robust to line breaks, hyphenation, ligatures and quote/dash variants).
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field, replace

from paperparse.geometry import union
from paperparse.model import BBox
from paperparse.pdf.atoms import DocAtoms, Line, Word
from paperparse.textnorm import norm_match_map, norm_match_spans, squash

__all__ = ["Location", "SourceBlock", "PdfIndex", "EntryLabel", "line_size", "CROSS_MIN",
           "BODY_LINE_MIN", "SECTION_NUMBER"]

CROSS_MIN = 6  # min squash chars on each side of a cross-block split
BODY_LINE_MIN = 25  # min characters of a line that counts as body text
# A printed section-number token in squash form (lower case, no spaces): "3", "3.1.",
# "a.", "b.2", "iv.", "appendix", "appendixb", "appendixa.". A bare letter or roman
# numeral needs its punctuation ("a." but not the article "a").
SECTION_NUMBER = re.compile(
    r"\d+(?:\.\d+)*[.):]?"
    r"|(?:[a-z]|[ivxlc]+)(?:\.\d+)+[.):]?"
    r"|(?:[a-z]|[ivxlc]+)[.):]"
    r"|appendix(?:[a-z]|\d+)?(?:\.\d+)*[.):]?")

# PKG-99: the printed label of a bibliography entry at the start of a text line, "[12]"
# (form "bracket") or "12." followed by white space or the end of the line (form "dot").
_ENTRY_BRACKET = re.compile(r"\[(\d{1,4})\]")
_ENTRY_DOT = re.compile(r"(\d{1,4})\.(?:\s|$)")


@dataclass(frozen=True)
class EntryLabel:
    """The label printed in front of a bibliography entry (PKG-99) and the text line that
    carries it."""

    form: str  # "bracket" | "dot"
    number: int
    page: int
    bbox: BBox  # of the label line


def _entry_label_of(text: str) -> tuple[str, int] | None:
    s = text.strip()
    m = _ENTRY_BRACKET.match(s)
    if m:
        return "bracket", int(m.group(1))
    m = _ENTRY_DOT.match(s)
    if m:
        return "dot", int(m.group(1))
    return None


@dataclass
class Location:
    """Where a string was found. For a cross-block match, ``page``/``bbox``/``column``/
    ``offset`` describe the left part and ``page2``/``column2`` the right part (``None``
    for single-block locations). ``offset`` is the squash offset of the match inside its
    (left) source block. ``wrapped`` is True when ``locate(after=...)`` found no candidate
    after ``after`` and fell back to the first candidate."""

    page: int
    bbox: BBox
    line_ids: list[str]
    column: int | None
    cross_block: bool
    offset: int = 0
    page2: int | None = None
    column2: int | None = None
    wrapped: bool = False


@dataclass
class SourceBlock:
    page: int
    index: int  # position among the page's blocks (first-appearance order)
    src_block: int
    lines: list[Line]
    text: str  # squash text of the lines joined by a space
    line_of: list[int] = field(default_factory=list)  # squash offset -> index into lines
    top: float = 0.0


def line_size(ln: Line) -> float:
    """Font size covering the most characters of the line (0.0 for no spans)."""
    sizes: Counter[float] = Counter()
    for sp in ln.spans:
        sizes[round(sp.size, 1)] += len(sp.text)
    if not sizes:
        return 0.0
    return max(sizes.items(), key=lambda kv: (kv[1], kv[0]))[0]


def _same_row(left: Line, right: Line) -> bool:
    """`left` is printed on the row of `right`, in front of it: the vertical overlap of the
    two bboxes is at least half the smaller height and `left` ends before `right` starts
    (1 pt tolerance)."""
    a, b = left.bbox, right.bbox
    overlap = min(a[3], b[3]) - max(a[1], b[1])
    return overlap >= 0.5 * min(a[3] - a[1], b[3] - b[1]) and a[2] <= b[0] + 1.0


def _build_block(page: int, index: int, src: int, lines: list[Line]) -> SourceBlock:
    parts: list[str] = []
    starts: list[int] = []
    pos = 0
    for k, ln in enumerate(lines):
        if k:
            parts.append(" ")
            pos += 1
        starts.append(pos)
        parts.append(ln.text)
        pos += len(ln.text)
    raw = "".join(parts)
    sq, srcs = norm_match_map(raw, "squash")
    line_of = [max(0, bisect_right(starts, j) - 1) for j in srcs]
    top = min(ln.bbox[1] for ln in lines)
    return SourceBlock(page=page, index=index, src_block=src, lines=lines, text=sq,
                       line_of=line_of, top=top)


class PdfIndex:
    """Squash-normalized source blocks of a PDF plus column geometry."""

    def __init__(self, atoms: DocAtoms) -> None:
        self.atoms = atoms
        self.blocks: list[SourceBlock] = []
        self.page_blocks: dict[int, list[SourceBlock]] = {}
        for pa in atoms.pages:
            groups: dict[int, list[Line]] = {}
            for ln in pa.lines:
                groups.setdefault(ln.src_block, []).append(ln)
            pbs = [_build_block(pa.index, i, src, lns)
                   for i, (src, lns) in enumerate(groups.items())]
            pbs = [b for b in pbs if b.text]
            self.page_blocks[pa.index] = pbs
            self.blocks.extend(pbs)
        chars: Counter[float] = Counter()
        for pa in atoms.pages:
            for ln in pa.lines:
                for sp in ln.spans:
                    chars[round(sp.size, 1)] += len(sp.text.strip())
        self.body_size: float = (max(chars.items(), key=lambda kv: (kv[1], kv[0]))[0]
                                 if chars else 0.0)
        self._two_col: dict[int, bool] = {}
        self._page_squash: dict[int, str] | None = None
        self._line_squash: list[str] | None = None
        self._block_by_line: dict[str, SourceBlock] | None = None
        self._skip: set[int] | None = None

    # ------------------------------------------------------------ geometry
    @property
    def n_pages(self) -> int:
        return len(self.atoms.pages)

    def is_body_size(self, size: float) -> bool:
        return self.body_size > 0 and abs(size - self.body_size) <= 0.1 * self.body_size

    def body_extent(self, page: int,
                    exclude: Collection[str] = ()) -> tuple[float, float] | None:
        """(top, bottom) y of the page's body text: from the top of the first to the
        bottom of the last line with body font size and >= 25 characters, ignoring the
        line ids in `exclude`. None when the page has no such line (addendum §27.3)."""
        body = [ln for ln in self.atoms.pages[page].lines
                if ln.id not in exclude
                and len(ln.text) >= BODY_LINE_MIN and self.is_body_size(line_size(ln))]
        if not body:
            return None
        return min(ln.bbox[1] for ln in body), max(ln.bbox[3] for ln in body)

    def two_column(self, page: int) -> bool:
        if page not in self._two_col:
            pa = self.atoms.pages[page]
            body = [ln for ln in pa.lines
                    if len(ln.text) >= BODY_LINE_MIN and self.is_body_size(line_size(ln))]
            if len(body) < 8:
                res = False
            else:
                width = max(ln.bbox[2] for ln in body) - min(ln.bbox[0] for ln in body)
                narrow = sum(1 for ln in body if ln.bbox[2] - ln.bbox[0] < 0.55 * width)
                res = width > 0 and narrow >= 0.6 * len(body)
            self._two_col[page] = res
        return self._two_col[page]

    def column_of(self, page: int, bbox: BBox) -> int | None:
        if not self.two_column(page):
            return None
        mid = self.atoms.pages[page].width / 2.0
        if bbox[0] < mid - 10 and bbox[2] > mid + 10:
            return None
        return 0 if (bbox[0] + bbox[2]) / 2.0 < mid else 1

    @staticmethod
    def order_key(loc: Location) -> tuple[int, int, float, int]:
        """(page, column or 0, top y, offset in block) — the order of candidates."""
        return (loc.page, loc.column or 0, loc.bbox[1], loc.offset)

    # ------------------------------------------------------------ matching
    def _loc(self, block: SourceBlock, start: int, end: int, cross: bool = False,
             extra_lines: list[Line] | None = None) -> Location:
        idx = sorted(set(block.line_of[start:end]))
        lines = [block.lines[i] for i in idx]
        bbox = union(*(ln.bbox for ln in lines))
        ids = [ln.id for ln in lines] + [ln.id for ln in (extra_lines or [])]
        return Location(page=block.page, bbox=bbox, line_ids=ids,
                        column=self.column_of(block.page, bbox), cross_block=cross,
                        offset=start)

    @staticmethod
    def _offsets(text: str, q: str) -> list[int]:
        """Every (possibly overlapping) start offset of `q` in `text`."""
        out: list[int] = []
        i = text.find(q)
        while i >= 0:
            out.append(i)
            i = text.find(q, i + 1)
        return out

    def _single_candidates(self, q: str) -> list[Location]:
        return [self._loc(b, i, i + len(q)) for b in self.blocks
                for i in self._offsets(b.text, q)]

    def candidates(self, fragment: str) -> list[Location]:
        """All candidate locations of `fragment`: every occurrence in every source block
        (each with its offset); only when there is none, the two-block matches; only when
        there is none of those either, the block-chain matches (``_chain_candidates``).
        Ordered by ``order_key`` (page, column, top y, offset in block)."""
        q = squash(fragment)
        if not q:
            return []
        out = self._single_candidates(q)
        if not out:
            out = self._cross_candidates(fragment)
        if not out:
            out = self._chain_candidates(q)
        out.sort(key=self.order_key)
        return out

    def _block_of_line(self, line_id: str) -> SourceBlock | None:
        if self._block_by_line is None:
            self._block_by_line = {ln.id: b for b in self.blocks for ln in b.lines}
        return self._block_by_line.get(line_id)

    def entry_label(self, loc: Location) -> EntryLabel | None:
        """The printed label of the bibliography entry located at `loc` (PKG-99): starting
        at the text line on which `loc` begins, walk back over the lines of its source
        block, then over the lines of the preceding source blocks of the same page (in
        ``page_blocks`` order, last line first); the first line whose stripped raw text
        starts with ``[n]`` or ``n.`` + white space / end of line (n = 1-4 digits) gives
        the label. The walk never leaves the page; None when no line carries a label."""
        if not loc.line_ids:
            return None
        blk = self._block_of_line(loc.line_ids[0])
        if blk is None:
            return None
        li = next(k for k, ln in enumerate(blk.lines) if ln.id == loc.line_ids[0])
        pbs = self.page_blocks.get(blk.page, [])
        pos = next((k for k, b in enumerate(pbs) if b is blk), 0)
        walk = [*reversed(blk.lines[:li + 1])]
        for b in reversed(pbs[:pos]):
            walk.extend(reversed(b.lines))
        for ln in walk:
            lab = _entry_label_of(ln.text)
            if lab is not None:
                return EntryLabel(form=lab[0], number=lab[1], page=blk.page, bbox=ln.bbox)
        return None

    def entry_label_key(self, lab: EntryLabel) -> tuple[int, int, float, float]:
        """Print order of entry labels (PKG-99): (page, side, top y, x0) of the label line,
        side = 0 when the line starts left of the page middle, else 1. A label line starts
        at the left edge of its column, so no column test (``two_column``) is needed."""
        side = 0 if lab.bbox[0] < self.atoms.pages[lab.page].width / 2.0 else 1
        return (lab.page, side, lab.bbox[1], lab.bbox[0])

    def starts_line(self, loc: Location, *, number_prefix: bool = False) -> bool:
        """True when the match of `loc` begins at the first (squash) character of a text
        line: either the block starts there or the preceding squash character belongs to
        another line. With `number_prefix`, the line may begin with a section-number token
        before the match ("A. Title", "3.1 Title", "IV. TITLE", "Appendix B Title";
        ``SECTION_NUMBER``). For a cross-block location the left part is checked."""
        if not loc.line_ids:
            return False
        blk = self._block_of_line(loc.line_ids[0])
        if blk is None or not (0 <= loc.offset < len(blk.line_of)):
            return False
        i = loc.offset
        li = blk.line_of[i]
        j = i
        while j > 0 and blk.line_of[j - 1] == li:
            j -= 1
        if j == i:
            return True
        return number_prefix and SECTION_NUMBER.fullmatch(blk.text[j:i]) is not None

    def _cross_candidates(self, fragment: str, right_min: int = CROSS_MIN) -> list[Location]:
        """Fragment split across two source blocks: the left part ends one block, the right
        part starts another block that comes AFTER it — on the same page with a larger
        ``order_key`` (column, top y), or anywhere on the next page.

        The split may fall anywhere in the squash string, so a word hyphenated across the
        block boundary ("de-" | "tection") is found too; the left part must have at least
        ``CROSS_MIN`` squash chars, the right part at least `right_min`.
        """
        q = squash(fragment)
        out: list[Location] = []
        right_min = max(1, right_min)
        if len(q) < CROSS_MIN + right_min:
            return out
        seed = q[:CROSS_MIN]
        seen: set[tuple[int, int, int, int]] = set()
        for lb in self.blocks:
            tail_start = max(0, len(lb.text) - (len(q) - right_min))
            pos = lb.text.find(seed, tail_start)
            while pos >= 0:
                k = len(lb.text) - pos  # q[:k] would be the left part
                if CROSS_MIN <= k <= len(q) - right_min and q.startswith(lb.text[pos:]):
                    right = q[k:]
                    left = self._loc(lb, pos, len(lb.text))
                    lkey = self.order_key(left)
                    for rb in self.page_blocks.get(lb.page, []) + self.page_blocks.get(
                            lb.page + 1, []):
                        if rb is lb or not rb.text.startswith(right):
                            continue
                        key = (lb.page, lb.index, rb.page, rb.index)
                        if key in seen:
                            continue
                        rlines = [rb.lines[i] for i in sorted(set(rb.line_of[:len(right)]))]
                        rbox = union(*(ln.bbox for ln in rlines))
                        rcol = self.column_of(rb.page, rbox)
                        if rb.page == lb.page and (rb.page, rcol or 0, rbox[1], 0) <= lkey:
                            continue  # the right part precedes the left part
                        seen.add(key)
                        out.append(replace(left, cross_block=True,
                                           line_ids=left.line_ids + [ln.id for ln in rlines],
                                           page2=rb.page, column2=rcol))
                pos = lb.text.find(seed, pos + 1)
        return out

    # ------------------------------------------------------------ block chains (PKG-85)
    def _part_key(self, page: int, lines: list[Line]) -> tuple[int, int, float]:
        """(page, column or 0, top y) of the matched lines of one chain part."""
        box = union(*(ln.bbox for ln in lines))
        return (page, self.column_of(page, box) or 0, box[1])

    def _skippable(self) -> set[int]:
        """Positions (in ``self.blocks``) of the blocks a chain may pass over at a page or
        column break: page furniture (every line a furniture line, ``testgen.
        furniture_lines``: running head, page number, arXiv stamp) and float material (no
        body line: no line in body font size with >= ``BODY_LINE_MIN`` characters —
        figure text, table cells, small-print captions, footnotes)."""
        if self._skip is None:
            from paperparse.bench.testgen import furniture_lines  # testgen imports locate

            furn = {ln.id for _, ln in furniture_lines(self)}
            skip: set[int] = set()
            for k, b in enumerate(self.blocks):
                if all(ln.id in furn for ln in b.lines):
                    skip.add(k)
                elif not any(len(ln.text) >= BODY_LINE_MIN
                             and self.is_body_size(line_size(ln)) for ln in b.lines):
                    skip.add(k)
            self._skip = skip
        return self._skip

    def _chain_candidates(self, q: str) -> list[Location]:
        """Squash string `q` printed over a chain of >= 2 source blocks that are
        consecutive in the PDF's block order (PKG-85; fallback of ``candidates`` /
        ``count`` when no single-block or two-block match exists): the first part ends a
        block and has >= ``CROSS_MIN`` squash chars, every middle part is a whole block,
        the last part starts a block (any length >= 1). Each next part lies after the
        previous one — same page with a larger (column, top y), or on the next page. At a
        page or column break, furniture and float blocks between two parts are passed over
        (``_skippable``); elsewhere the parts are adjacent blocks."""
        out: list[Location] = []
        if len(q) <= CROSS_MIN:
            return out
        pos_of = {id(b): k for k, b in enumerate(self.blocks)}
        seed = q[:CROSS_MIN]
        for lb in self.blocks:
            tail_start = max(0, len(lb.text) - (len(q) - 1))
            pos = lb.text.find(seed, tail_start)
            while pos >= 0:
                k = len(lb.text) - pos
                if CROSS_MIN <= k < len(q) and q.startswith(lb.text[pos:]):
                    left = self._loc(lb, pos, len(lb.text))
                    first_lines = [lb.lines[i] for i in sorted(set(lb.line_of[pos:]))]
                    parts = self._extend_chain(pos_of[id(lb)] + 1, q[k:],
                                               self._part_key(lb.page, first_lines))
                    if parts is not None:
                        extra = [ln for _, lns in parts for ln in lns]
                        last, last_lines = parts[-1]
                        rbox = union(*(ln.bbox for ln in last_lines))
                        out.append(replace(left, cross_block=True,
                                           line_ids=left.line_ids + [ln.id for ln in extra],
                                           page2=last.page,
                                           column2=self.column_of(last.page, rbox)))
                pos = lb.text.find(seed, pos + 1)
        return out

    def _extend_chain(self, j: int, rest: str, prev: tuple[int, int, float]
                      ) -> list[tuple[SourceBlock, list[Line]]] | None:
        """Parts (block, matched lines) covering `rest` from block position `j` on, or
        None. `prev` is the (page, column, top) of the previous part."""
        skip = self._skippable()
        skipped = False
        while j < len(self.blocks):
            nb = self.blocks[j]
            if nb.page - prev[0] not in (0, 1):
                return None
            if nb.text.startswith(rest) or (rest.startswith(nb.text)
                                            and len(nb.text) < len(rest)):
                n = min(len(rest), len(nb.text))
                lines = [nb.lines[i] for i in sorted(set(nb.line_of[:n]))]
                key = self._part_key(nb.page, lines)
                ok = key[0] == prev[0] + 1 or (key[0] == prev[0] and key[1:] > prev[1:])
                if skipped and key[0] == prev[0] and key[1] == prev[1]:
                    ok = False  # passing over blocks needs a page or column break
                if ok:
                    if n == len(rest):
                        return [(nb, lines)]
                    tail = self._extend_chain(j + 1, rest[n:], key)
                    if tail is not None:
                        return [(nb, lines), *tail]
            if j not in skip:
                return None
            skipped = True
            j += 1
        return None

    def locate(self, fragment: str, *, after: Location | None = None,
               line_start: bool = False) -> Location | None:
        """The first candidate strictly after `after` (by ``order_key``). When there is none
        but candidates exist, the first candidate with ``wrapped=True``. `line_start`: only
        candidates that begin a text line, optionally after a printed section-number
        token, count (``starts_line(number_prefix=True)``; line-anchored location)."""
        cands = self.candidates(fragment)
        if line_start:
            cands = [c for c in cands if self.starts_line(c, number_prefix=True)]
        if not cands:
            return None
        if after is None:
            return cands[0]
        ak = self.order_key(after)
        for c in cands:
            if self.order_key(c) > ak:
                return c
        return replace(cands[0], wrapped=True)

    def count(self, text: str) -> int:
        """Single-block occurrences (several in one block count separately) plus
        cross-block matches. For counting, the right part of a cross-block match may be
        shorter than ``CROSS_MIN`` (a 12-word test string may end a few characters into
        the next block); a larger count only makes a uniqueness check stricter. When
        there is none of these, the number of block-chain matches."""
        q = squash(text)
        if not q:
            return 0
        single = sum(len(self._offsets(b.text, q)) for b in self.blocks)
        n = single + len(self._cross_candidates(text, right_min=1))
        # block chains only when nothing else matches: a string counted today keeps its
        # count, so uniqueness checks of test strings behave as before (PKG-85)
        return n if n else len(self._chain_candidates(q))

    def occurs(self, text: str) -> bool:
        """True when squash(text) occurs inside some single source block."""
        q = squash(text)
        return bool(q) and any(q in b.text for b in self.blocks)

    def ends_line(self, text: str) -> bool:
        """True when some text line of the PDF ends with `text` (squash forms)."""
        q = squash(text)
        if not q:
            return False
        if self._line_squash is None:
            self._line_squash = [squash(ln.text) for pa in self.atoms.pages for ln in pa.lines]
        return any(s.endswith(q) for s in self._line_squash)

    def line_prefix(self, loc: Location, strings: Iterable[str], tail: str) -> str | None:
        """The printed text of the line on which `loc` starts, before `tail` (PKG-89: the
        label printed in front of a heading title). The match of `loc` is the first of
        `strings` found at ``loc.offset``; each string ends with `tail`. For a cross-block
        location the match runs on through the blocks of ``loc.line_ids`` (in that order),
        so a label printed in the left part and a title in the right part ("APPENDIX" |
        "A" | "TITLE") are read too. Returns the raw text from the start of the match line
        up to the first character of `tail`, whitespace collapsed and stripped ("" when
        the line starts with `tail`); None when `loc` does not start a line
        (``starts_line(number_prefix=True)``) or no string matches at the offset.
        PKG-97 (rule R): when the match begins its own Line, the preceding Lines of the same
        block that are printed on the same row in front of it are read too; when their
        squash text is a ``SECTION_NUMBER`` token their raw text leads the result
        ("A." | "Title" gives "A."). Lines of other blocks are not read by this rule."""
        if not loc.line_ids or not self.starts_line(loc, number_prefix=True):
            return None
        blocks: list[SourceBlock] = []
        for lid in loc.line_ids if loc.cross_block else loc.line_ids[:1]:
            b = self._block_of_line(lid)
            if b is None:
                return None
            if not blocks or b is not blocks[-1]:
                blocks.append(b)
        lines = [ln for b in blocks for ln in b.lines]
        raw = " ".join(ln.text for ln in lines)
        sq, spans = norm_match_spans(raw, "squash")
        if sq != "".join(b.text for b in blocks):  # defensive: blocks squash the same way
            return None
        off, qt = loc.offset, squash(tail)
        start = None
        for s in strings:
            q = squash(s)
            if q and q.endswith(qt) and sq.startswith(q, off):
                start = off + len(q) - len(qt)
                break
        if start is None or start >= len(sq):
            return None
        li = blocks[0].line_of[off]
        line_start = sum(len(ln.text) + 1 for ln in blocks[0].lines[:li])
        prefix = " ".join(raw[line_start:spans[start][0]].split())
        if off > 0 and blocks[0].line_of[off - 1] == li:
            return prefix
        # PKG-97 rule R: the match begins its own Line. The label may be printed on the
        # same row but cut into separate Lines of the same block ("A." | "Title"): walk
        # back over the block's preceding Lines while each one sits on the printed row of
        # the Line to its right; their text is the label when it is a section-number token.
        row: list[Line] = []
        right = blocks[0].lines[li]
        for k in range(li - 1, -1, -1):
            left = blocks[0].lines[k]
            if not _same_row(left, right):
                break
            row.insert(0, left)
            right = left
        p = "".join(squash(ln.text) for ln in row)
        if p and SECTION_NUMBER.fullmatch(p):
            return " ".join(" ".join([*(ln.text for ln in row), prefix]).split())
        return prefix

    def page_squash(self, page: int) -> str:
        return "".join(b.text for b in self.page_blocks.get(page, []))

    def locate_words(self, text: str, page: int, bbox: BBox | None = None) -> list[Word] | None:
        q = squash(text)
        if not q:
            return None
        pa = self.atoms.pages[page]
        words = pa.words_in(bbox) if bbox is not None else list(pa.words)
        sq = [squash(w.text) for w in words]
        for i in range(len(words)):
            acc = ""
            for j in range(i, len(words)):
                acc += sq[j]
                if acc == q:
                    return words[i:j + 1]
                if not q.startswith(acc):
                    break
        return None
