"""In-memory atoms extracted from a PDF (DESIGN §4).

All bboxes and points are in PyMuPDF page space with the page rotation applied
(``page.rect``, top-left origin): the space of the image returned by `render_page`.
`Line.dir` and `RuleLine.horizontal` refer to that displayed orientation. Every bbox
is finite and ordered (x0 <= x1, y0 <= y1); atoms that cannot satisfy this are dropped
by `extract` and counted in `PageAtoms.dropped_atoms`.
Pages are 0-based everywhere, including ``LinkAtom.dest_page`` and ``DocAtoms.toc``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from paperparse.geometry import center
from paperparse.model import BBox

Point = tuple[float, float]
LinkKind = Literal["uri", "goto", "named", "other"]
TextLayerKind = Literal["native", "suspect", "none"]

__all__ = [
    "Char", "Span", "Line", "Word", "LinkAtom", "ImageAtom", "DrawingCluster", "RuleLine",
    "PageAtoms", "DocAtoms", "Point", "LinkKind", "TextLayerKind",
]


@dataclass(slots=True)
class Char:
    c: str
    bbox: BBox


@dataclass(slots=True)
class Span:
    text: str
    bbox: BBox
    font: str
    size: float
    flags: int
    color: int
    origin: Point
    bold: bool = False
    italic: bool = False
    mono: bool = False
    superscript: bool = False
    subscript: bool = False
    math_font: bool = False
    chars: list[Char] = field(default_factory=list)


@dataclass(slots=True)
class Line:
    id: str
    page: int
    bbox: BBox
    spans: list[Span]
    text: str
    dir: Point
    baseline_y: float
    src_block: int


@dataclass(slots=True)
class Word:
    id: str
    text: str
    bbox: BBox
    line_id: str
    char_start: int
    char_end: int


@dataclass(slots=True)
class LinkAtom:
    page: int
    bbox: BBox
    kind: LinkKind
    uri: str | None = None
    dest_page: int | None = None
    dest_point: Point | None = None
    dest_name: str | None = None


@dataclass(slots=True)
class ImageAtom:
    page: int
    bbox: BBox
    xref: int
    width: int
    height: int


@dataclass(slots=True)
class DrawingCluster:
    page: int
    bbox: BBox
    n_paths: int
    n_hv_lines: int
    is_rule_only: bool


@dataclass(slots=True)
class RuleLine:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    width: float
    horizontal: bool


def _centre_in(b: BBox, region: BBox) -> bool:
    cx, cy = center(b)
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


@dataclass(slots=True)
class PageAtoms:
    index: int
    width: float
    height: float
    rotation: int
    text_layer: TextLayerKind
    lines: list[Line] = field(default_factory=list)
    words: list[Word] = field(default_factory=list)
    links: list[LinkAtom] = field(default_factory=list)
    images: list[ImageAtom] = field(default_factory=list)
    drawings: list[DrawingCluster] = field(default_factory=list)
    rules: list[RuleLine] = field(default_factory=list)
    dropped_atoms: int = 0  # atoms dropped by `extract` for a non-finite coordinate

    def words_in(self, bbox: BBox) -> list[Word]:
        """Words whose centre lies inside `bbox` (edges inclusive)."""
        return [w for w in self.words if _centre_in(w.bbox, bbox)]

    def lines_in(self, bbox: BBox) -> list[Line]:
        """Lines whose centre lies inside `bbox` (edges inclusive)."""
        return [ln for ln in self.lines if _centre_in(ln.bbox, bbox)]


@dataclass(slots=True)
class DocAtoms:
    path: str
    sha256: str
    pages: list[PageAtoms]
    toc: list[tuple[int, str, int]] = field(default_factory=list)  # (level, title, 0-based page; -1 = none)
    pdf_metadata: dict = field(default_factory=dict)
    _line_index: dict[str, Line] | None = field(default=None, init=False, repr=False,
                                                compare=False)

    def line(self, line_id: str) -> Line:
        """The Line with id `line_id`; KeyError if absent."""
        idx = self._line_index
        if idx is None or line_id not in idx:
            idx = {ln.id: ln for p in self.pages for ln in p.lines}
            self._line_index = idx
        return idx[line_id]
