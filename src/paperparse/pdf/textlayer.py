"""Text-layer providers: lines/spans/chars and words per page (DESIGN §4, §18.1).

`NativeTextLayer` reads PyMuPDF ``rawdict`` output. Nothing outside ``paperparse.pdf``
may call PyMuPDF text APIs directly.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from os import PathLike
from typing import Any, Protocol, runtime_checkable

import pymupdf

from paperparse.geometry import area, intersect, union
from paperparse.pdf import pdf_locked
from paperparse.pdf.atoms import Char, Line, PageAtoms, Span, TextLayerKind, Word

__all__ = [
    "TextLayerProvider", "NativeTextLayer", "classify_text_layer", "MATH_FONT_RE",
    "PageRotation", "page_rotation", "pinned_quad_corrections",
]

MATH_FONT_RE = re.compile(
    r"(?i)(CMMI|CMSY|CMEX|MSAM|MSBM|EUFM|EUSM|RSFS|Math|Symbol|STIX.*Math|LMMath|MathJax"
    r"|txmi|pxmi|MTMI|NewTXMI|cmbsy|cmmib)"
)
_BOLD_RE = re.compile(r"Bold")
_ITALIC_RE = re.compile(r"Italic|Oblique")
_MONO_RE = re.compile(r"Mono|Courier|Typewriter|CMTT")

# Merge / flag thresholds (package 04 rules).
BASELINE_TOL = 0.3      # x larger font size
SPACE_W = 0.28          # S = SPACE_W x larger font size
MERGE_GAP = 1.2         # x S
SYNTH_SPACE_GAP = 0.15  # x font size
SUP_SIZE_RATIO = 0.8
SUP_SHIFT = 0.15        # x dominant size


@runtime_checkable
class TextLayerProvider(Protocol):
    """Produces per-page text atoms.

    `pages()` fills ``index, width, height, rotation, text_layer, lines, words`` and
    leaves ``links, images, drawings, rules`` empty. All coordinates are in the rotated
    page space (the space of ``page.rect`` and of `render_page`); `Line.dir` is
    expressed in that space too.
    """

    name: str

    def pages(self, pdf_path: str | PathLike[str]) -> list[PageAtoms]: ...


# --------------------------------------------------------------------------
# Rotation: unrotated page space -> rotated (displayed / rendered) page space
# --------------------------------------------------------------------------
class PageRotation:
    """Affine map from a page's unrotated space to its rotated space (``page.rect``).

    Built from ``page.rotation_matrix``; only used for rotations other than 0.
    """

    __slots__ = ("a", "b", "c", "d", "e", "f")

    def __init__(self, m: Any) -> None:
        self.a, self.b, self.c, self.d = float(m[0]), float(m[1]), float(m[2]), float(m[3])
        self.e, self.f = float(m[4]), float(m[5])

    def point(self, x: float, y: float) -> tuple[float, float]:
        return (self.a * x + self.c * y + self.e, self.b * x + self.d * y + self.f)

    def vector(self, dx: float, dy: float) -> tuple[float, float]:
        vx, vy = self.a * dx + self.c * dy, self.b * dx + self.d * dy
        return (vx + 0.0, vy + 0.0)  # no negative zeros

    def bbox(self, b: Any) -> tuple[float, float, float, float]:
        x0, y0 = self.point(float(b[0]), float(b[1]))
        x1, y1 = self.point(float(b[2]), float(b[3]))
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def page_rotation(page: pymupdf.Page) -> PageRotation | None:
    """The unrotated -> rotated map of `page`; None when the page is not rotated."""
    if int(page.rotation) % 360 == 0:
        return None
    return PageRotation(page.rotation_matrix)


# --------------------------------------------------------------------------
# Fragments (one PyMuPDF line each) and merging
# --------------------------------------------------------------------------
@dataclass(slots=True)
class _Frag:
    spans: list[Span]
    dir: tuple[float, float]
    block: int
    order: int  # emission order of the first fragment
    bbox: tuple[float, float, float, float] = field(default=(0.0, 0.0, 0.0, 0.0))

    @property
    def text(self) -> str:
        return "".join(s.text for s in self.spans)

    @property
    def baseline(self) -> float:
        # baseline of the first largest span (a leading superscript does not count)
        big = self.size
        return next(s.origin[1] for s in self.spans if s.size == big)

    @property
    def size(self) -> float:
        return max(s.size for s in self.spans)


def _bbox(b: Any) -> tuple[float, float, float, float]:
    return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))


def _span_from_raw(s: dict, rot: PageRotation | None = None) -> Span | None:
    box = _bbox if rot is None else rot.bbox
    chars = [Char(c=ch["c"], bbox=box(ch["bbox"])) for ch in s.get("chars", ()) if ch["c"]]
    if not chars:
        return None
    font = s.get("font", "") or ""
    flags = int(s.get("flags", 0))
    ox, oy = float(s["origin"][0]), float(s["origin"][1])
    return Span(
        text="".join(ch.c for ch in chars),
        bbox=box(s["bbox"]),
        font=font,
        size=float(s.get("size", 0.0)),
        flags=flags,
        color=int(s.get("color", 0)),
        origin=(ox, oy) if rot is None else rot.point(ox, oy),
        bold=bool(flags & pymupdf.TEXT_FONT_BOLD) or bool(_BOLD_RE.search(font)),
        italic=bool(flags & pymupdf.TEXT_FONT_ITALIC) or bool(_ITALIC_RE.search(font)),
        mono=bool(flags & pymupdf.TEXT_FONT_MONOSPACED) or bool(_MONO_RE.search(font)),
        math_font=bool(MATH_FONT_RE.search(font)),
        chars=chars,
    )


def _is_horizontal(d: tuple[float, float]) -> bool:
    return abs(d[1]) < 1e-3 and d[0] > 0


def _try_merge(a: _Frag, b: _Frag) -> bool:
    """Whether fragments `a` and `b` belong to one Line (rule 2)."""
    if not (_is_horizontal(a.dir) and _is_horizontal(b.dir)):
        return False  # only horizontal left-to-right text is merged
    big = max(a.size, b.size)
    if abs(a.baseline - b.baseline) >= BASELINE_TOL * big:
        return False
    left, right = (a, b) if a.bbox[0] <= b.bbox[0] else (b, a)
    gap = right.bbox[0] - left.bbox[2]
    return gap < MERGE_GAP * SPACE_W * big


def _join(a: _Frag, b: _Frag) -> _Frag:
    """Concatenate two mergeable fragments left to right (rule 3)."""
    left, right = (a, b) if a.bbox[0] <= b.bbox[0] else (b, a)
    first = a if a.order <= b.order else b
    gap = right.bbox[0] - left.bbox[2]
    big = max(a.size, b.size)
    spans = list(left.spans)
    lt, rt = left.text, right.text
    if gap > SYNTH_SPACE_GAP * big and not lt[-1].isspace() and not rt[0].isspace():
        ls = left.spans[-1]
        sb = (left.bbox[2], ls.bbox[1], right.bbox[0], ls.bbox[3])
        spans.append(Span(
            text=" ", bbox=sb, font=ls.font, size=ls.size, flags=ls.flags, color=ls.color,
            origin=(left.bbox[2], ls.origin[1]), bold=ls.bold, italic=ls.italic, mono=ls.mono,
            math_font=ls.math_font, chars=[Char(c=" ", bbox=sb)],
        ))
    spans.extend(right.spans)
    return _Frag(spans=spans, dir=first.dir, block=first.block, order=first.order,
                 bbox=union(a.bbox, b.bbox))


def _merge_fragments(frags: list[_Frag]) -> list[_Frag]:
    out: list[_Frag] = []
    for f in frags:
        best_i, best_gap = -1, float("inf")
        for i, g in enumerate(out):
            if _try_merge(g, f):
                gap = max(f.bbox[0] - g.bbox[2], g.bbox[0] - f.bbox[2])
                if gap < best_gap:
                    best_i, best_gap = i, gap
        if best_i >= 0:
            out[best_i] = _join(out[best_i], f)
        else:
            out.append(f)
    out.sort(key=lambda g: g.order)
    return out


def _set_script_flags(spans: list[Span]) -> None:
    """superscript / subscript per span, relative to the line's dominant size."""
    weights: Counter[float] = Counter()
    for s in spans:
        weights[s.size] += sum(1 for ch in s.chars if not ch.c.isspace()) or 0
    if not any(weights.values()):
        for s in spans:
            weights[s.size] += len(s.chars)
    dom = max(weights.items(), key=lambda kv: (kv[1], kv[0]))[0]
    base = next(s.origin[1] for s in spans if s.size == dom)
    for s in spans:
        small = s.size < SUP_SIZE_RATIO * dom
        flag_sup = bool(s.flags & pymupdf.TEXT_FONT_SUPERSCRIPT)
        shift = base - s.origin[1]  # > 0: raised
        s.superscript = flag_sup or (small and shift >= SUP_SHIFT * dom)
        s.subscript = (not s.superscript) and small and -shift >= SUP_SHIFT * dom


# --------------------------------------------------------------------------
# Words and text-layer classification
# --------------------------------------------------------------------------
_WORD_RE = re.compile(r"\S+")


def _words(line: Line, page: int, start: int) -> list[Word]:
    # map every code point of line.text to the bbox of the Char it came from
    boxes = [ch.bbox for sp in line.spans for ch in sp.chars for _ in ch.c]
    out: list[Word] = []
    for m in _WORD_RE.finditer(line.text):
        out.append(Word(
            id=f"p{page:03d}-w{start + len(out):04d}",
            text=m.group(),
            bbox=union(*boxes[m.start():m.end()]),
            line_id=line.id,
            char_start=m.start(),
            char_end=m.end(),
        ))
    return out


def _is_bad_char(c: str) -> bool:
    o = ord(c)
    return (o == 0xFFFD or 0xE000 <= o <= 0xF8FF or 0xF0000 <= o <= 0xFFFFD
            or 0x100000 <= o <= 0x10FFFD)


def classify_text_layer(text: str, page_area: float,
                        image_bboxes: list[tuple[float, float, float, float]],
                        page_bbox: tuple[float, float, float, float]) -> TextLayerKind:
    """`none` / `suspect` / `native` per the package 04 rules."""
    chars = [c for c in text if not c.isspace()]
    if len(chars) < 20 and page_area > 0:
        for b in image_bboxes:
            i = intersect(b, page_bbox)
            if i is not None and area(i) > 0.5 * page_area:
                return "none"
    if chars and sum(_is_bad_char(c) for c in chars) > 0.05 * len(chars):
        return "suspect"
    if "(cid:" in text:
        return "suspect"
    return "native"


# --------------------------------------------------------------------------
# Provider
# --------------------------------------------------------------------------
# PyMuPDF default of TOOLS.unset_quad_corrections (ascender/descender quad corrections on).
QUAD_CORRECTIONS_SKIP_DEFAULT = False


@contextmanager
def pinned_quad_corrections() -> Iterator[None]:
    """Pin PyMuPDF's process-global quad-correction setting to its default, then restore.

    ``import pymupdf4llm`` calls ``TOOLS.unset_quad_corrections(True)``, which moves line
    bboxes; extraction must not depend on what was imported earlier in the process.
    ``unset_quad_corrections()`` with no argument is the getter.
    """
    prev = bool(pymupdf.TOOLS.unset_quad_corrections())
    pymupdf.TOOLS.unset_quad_corrections(QUAD_CORRECTIONS_SKIP_DEFAULT)
    try:
        yield
    finally:
        pymupdf.TOOLS.unset_quad_corrections(prev)


class NativeTextLayer:
    """`TextLayerProvider` backed by the PDF's own text layer (PyMuPDF rawdict)."""

    name: str = "native"

    @pdf_locked
    def pages(self, pdf_path: str | PathLike[str]) -> list[PageAtoms]:
        out: list[PageAtoms] = []
        with pymupdf.open(pdf_path) as doc:
            for page in doc:
                out.append(self.page_atoms(page))
        return out

    def page_atoms(self, page: pymupdf.Page) -> PageAtoms:
        """Atoms of `page`, in its rotated page space (the space of ``page.rect``)."""
        pno = page.number
        rot = page_rotation(page)
        # image blocks are not needed (and decoding them can take seconds per page)
        with pinned_quad_corrections():
            raw = page.get_text("rawdict",
                                flags=pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
        frags: list[_Frag] = []
        for block in raw.get("blocks", ()):
            if block.get("type", 0) != 0:
                continue
            for ln in block.get("lines", ()):
                spans = [s for s in (_span_from_raw(r, rot) for r in ln.get("spans", ())) if s]
                if not spans:
                    continue
                if not "".join(s.text for s in spans).strip():
                    continue
                ldir = (float(ln["dir"][0]), float(ln["dir"][1]))
                frags.append(_Frag(
                    spans=spans,
                    dir=ldir if rot is None else rot.vector(*ldir),
                    block=int(block.get("number", -1)),
                    order=len(frags),
                    bbox=union(*(s.bbox for s in spans)),
                ))
        lines: list[Line] = []
        words: list[Word] = []
        for n, f in enumerate(_merge_fragments(frags)):
            _set_script_flags(f.spans)
            line = Line(
                id=f"p{pno:03d}-l{n:04d}",
                page=pno,
                bbox=f.bbox,
                spans=f.spans,
                text=f.text,
                dir=f.dir,
                baseline_y=f.spans[0].origin[1],
                src_block=f.block,
            )
            lines.append(line)
            words.extend(_words(line, pno, len(words)))

        rect = page.rect
        page_bbox = (rect.x0, rect.y0, rect.x1, rect.y1)
        box = _bbox if rot is None else rot.bbox
        img_boxes = [box(info["bbox"]) for info in page.get_image_info()]
        text = "".join(ln.text for ln in lines)
        return PageAtoms(
            index=pno,
            width=float(rect.width),
            height=float(rect.height),
            rotation=int(page.rotation),
            text_layer=classify_text_layer(text, area(page_bbox), img_boxes, page_bbox),
            lines=lines,
            words=words,
        )
