"""Stage 1: deterministic extraction of all PDF atoms (DESIGN §4).

Text comes from a `TextLayerProvider`; links, images, drawing clusters, rule lines,
TOC and metadata come from PyMuPDF here.

Coordinates: every atom is in the rotated page space (``page.rect``, the space of the
rendered page image). In PyMuPDF 2.1, ``get_text("rawdict")``, ``get_image_rects``,
``get_image_info``, ``get_drawings`` and ``cluster_drawings`` report unrotated
coordinates and are transformed with ``page.rotation_matrix``; ``get_links()`` source
rects, GOTO ``to`` points and ``resolve_link`` results are already rotated (for a
destination, with the destination page's rotation). Only the raw-PDF-space ``to`` of a
named destination is transformed here (with the destination page's matrices).

Validity: an atom with a non-finite coordinate is dropped (a Line together with its
Words) and counted in `PageAtoms.dropped_atoms`; inverted boxes are normalized.
"""

from __future__ import annotations

import hashlib
import math
from os import PathLike
from pathlib import Path
from typing import Any

import pymupdf

from paperparse.geometry import contains
from paperparse.pdf.atoms import (
    DocAtoms, DrawingCluster, ImageAtom, LinkAtom, PageAtoms, Point, RuleLine,
)
from paperparse.pdf import pdf_locked
from paperparse.pdf.textlayer import (
    NativeTextLayer, PageRotation, TextLayerProvider, page_rotation, pinned_quad_corrections,
)

__all__ = ["extract", "page_links", "page_images", "page_drawings"]

RULE_MAX_W = 2.0      # stroke width / shorter side of a rule stroke, pt
RULE_MIN_LEN = 10.0   # longer side of a rule stroke, pt
AXIS_TOL = 0.5        # max off-axis extent of an "axis-aligned" line, pt
CLUSTER_TOL = 3.0     # containment tolerance when counting paths in a cluster, pt
HASH_CHUNK = 1 << 20  # sha256 read size, bytes

BBoxT = tuple[float, float, float, float]


def _bbox(r: Any) -> BBoxT:
    return (float(r[0]), float(r[1]), float(r[2]), float(r[3]))


def _finite_point(x: float, y: float) -> Point | None:
    if math.isfinite(x) and math.isfinite(y):
        return (float(x), float(y))
    return None


# --------------------------------------------------------------------------
# Links
# --------------------------------------------------------------------------
def _resolve_named(doc: pymupdf.Document, lk: dict) -> tuple[int | None, Point | None]:
    """Named destination -> (0-based page, top-left point); (None, None) if unresolvable."""
    n_pages = doc.page_count
    name = lk.get("nameddest")
    if name:
        try:
            pno, x, y = doc.resolve_link("#" + name)
        except Exception:
            pno, x, y = -1, math.nan, math.nan
        if isinstance(pno, int) and 0 <= pno < n_pages:
            if math.isfinite(y) and not math.isfinite(x):
                x = 0.0  # /XYZ null y or /FitH y: only the vertical position is given
            return pno, _finite_point(x, y)
    # fallback: get_links() reports named destinations in PDF (bottom-left) space
    pno = lk.get("page", -1)
    to = lk.get("to")
    if isinstance(pno, int) and 0 <= pno < n_pages:
        if to is None:
            return pno, None
        try:
            dest = doc[pno]
            # PDF space -> unrotated top-left space -> rotated space of the destination
            pt = pymupdf.Point(to) * dest.transformation_matrix
            if int(dest.rotation) % 360:
                pt = pt * dest.rotation_matrix
        except Exception:
            return pno, None
        return pno, _finite_point(pt.x, pt.y)
    return None, None


def page_links(doc: pymupdf.Document, page: pymupdf.Page) -> list[LinkAtom]:
    out: list[LinkAtom] = []
    n_pages = doc.page_count
    for lk in page.get_links():
        kind = lk.get("kind")
        bbox = _bbox(lk["from"])
        atom = LinkAtom(page=page.number, bbox=bbox, kind="other")
        try:
            if kind == pymupdf.LINK_URI:
                atom.kind = "uri"
                atom.uri = lk.get("uri")
            elif kind == pymupdf.LINK_GOTO:
                atom.kind = "goto"
                pno = lk.get("page", -1)
                if isinstance(pno, int) and 0 <= pno < n_pages:
                    atom.dest_page = pno
                    to = lk.get("to")  # already in the destination's rotated page space
                    if to is not None:
                        atom.dest_point = _finite_point(to[0], to[1])
            elif kind == pymupdf.LINK_NAMED:
                atom.kind = "named"
                atom.dest_name = lk.get("nameddest") or lk.get("name")
                atom.dest_page, atom.dest_point = _resolve_named(doc, lk)
            else:
                atom.uri = lk.get("uri") or lk.get("file")
        except Exception:  # never raise on a malformed link
            atom.dest_page, atom.dest_point = None, None
        out.append(atom)
    return out


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------
def page_images(page: pymupdf.Page) -> list[ImageAtom]:
    rot = page_rotation(page)
    box = _bbox if rot is None else rot.bbox
    out: list[ImageAtom] = []
    seen: set[int] = set()
    for img in page.get_images(full=True):
        xref, width, height = int(img[0]), int(img[2]), int(img[3])
        if xref in seen:
            continue
        seen.add(xref)
        try:
            rects = page.get_image_rects(xref)
        except Exception:
            rects = []
        for r in rects:
            if r.is_empty or r.is_infinite:
                continue
            out.append(ImageAtom(page=page.number, bbox=box(r), xref=xref,
                                 width=width, height=height))
    return out


# --------------------------------------------------------------------------
# Drawings and rules
# --------------------------------------------------------------------------
def _rule_from_segment(p: Any, q: Any, stroke_w: float) -> tuple[BBoxT, float, bool] | None:
    dx, dy = abs(q.x - p.x), abs(q.y - p.y)
    if stroke_w >= RULE_MAX_W:
        return None
    if dy <= AXIS_TOL and dx >= RULE_MIN_LEN:
        y = (p.y + q.y) / 2
        return (min(p.x, q.x), y, max(p.x, q.x), y), stroke_w, True
    if dx <= AXIS_TOL and dy >= RULE_MIN_LEN:
        x = (p.x + q.x) / 2
        return (x, min(p.y, q.y), x, max(p.y, q.y)), stroke_w, False
    return None


def _rule_from_rect(r: Any) -> tuple[BBoxT, float, bool] | None:
    w, h = abs(r.x1 - r.x0), abs(r.y1 - r.y0)
    short, long_ = min(w, h), max(w, h)
    if short >= RULE_MAX_W or long_ < RULE_MIN_LEN:
        return None
    x0, y0, x1, y1 = min(r.x0, r.x1), min(r.y0, r.y1), max(r.x0, r.x1), max(r.y0, r.y1)
    if w >= h:
        y = (y0 + y1) / 2
        return (x0, y, x1, y), short, True
    x = (x0 + x1) / 2
    return (x, y0, x, y1), short, False


def _path_rules(path: dict) -> tuple[list[tuple[BBoxT, float, bool]], bool, int]:
    """(rule strokes of the path, every item is a rule stroke, # axis-aligned line items)."""
    ptype = path.get("type") or ""
    stroked = "s" in ptype
    stroke_w = float(path.get("width") or 0.0)
    rules: list[tuple[BBoxT, float, bool]] = []
    all_rules = True
    n_hv = 0
    items = path.get("items") or []
    for it in items:
        op = it[0]
        rule = None
        if op == "l":
            p, q = it[1], it[2]
            if abs(q.y - p.y) <= AXIS_TOL or abs(q.x - p.x) <= AXIS_TOL:
                n_hv += 1
            if stroked:
                rule = _rule_from_segment(p, q, stroke_w)
        elif op == "re":
            rule = _rule_from_rect(it[1])
        elif op == "qu":
            quad = it[1]
            if quad.is_rectangular:
                rule = _rule_from_rect(quad.rect)
        if rule is None:
            all_rules = False
        else:
            rules.append(rule)
    return rules, (all_rules and bool(items)), n_hv


def _rotate_geom(x: Any, rot: PageRotation) -> Any:
    if isinstance(x, pymupdf.Point):
        return pymupdf.Point(rot.point(x.x, x.y))
    if isinstance(x, pymupdf.Rect):  # also zero-area rects (MuPDF may special-case them)
        return pymupdf.Rect(rot.bbox(x))
    if isinstance(x, pymupdf.Quad):
        return pymupdf.Quad(*(pymupdf.Point(rot.point(q.x, q.y))
                              for q in (x.ul, x.ur, x.ll, x.lr)))
    return x


def _rotate_path(path: dict, rot: PageRotation) -> dict:
    """Shallow copy of a get_drawings() path with its rect and item geometry rotated."""
    out = dict(path)
    out["rect"] = pymupdf.Rect(rot.bbox(path["rect"]))
    out["items"] = [(it[0],) + tuple(_rotate_geom(x, rot) for x in it[1:])
                    for it in path.get("items") or []]
    return out


def page_drawings(page: pymupdf.Page) -> tuple[list[DrawingCluster], list[RuleLine]]:
    paths = page.get_drawings()
    pno = page.number
    rot = page_rotation(page)
    shown = paths if rot is None else [_rotate_path(path, rot) for path in paths]
    analysed = []
    rules: list[RuleLine] = []
    for path in shown:
        prules, is_rule, n_hv = _path_rules(path)
        analysed.append((_bbox(path["rect"]), is_rule, n_hv))
        for (x0, y0, x1, y1), w, horiz in prules:
            rules.append(RuleLine(page=pno, x0=x0, y0=y0, x1=x1, y1=y1, width=w,
                                  horizontal=horiz))
    clusters: list[DrawingCluster] = []
    # cluster_drawings only reads path["rect"] and clips to page.rect (rotated space)
    for rect in page.cluster_drawings(drawings=shown, clip=page.rect):
        cb = _bbox(rect)
        inside = [a for a in analysed if contains(cb, a[0], tol=CLUSTER_TOL)]
        clusters.append(DrawingCluster(
            page=pno,
            bbox=cb,
            n_paths=len(inside),
            n_hv_lines=sum(a[2] for a in inside),
            is_rule_only=bool(inside) and all(a[1] for a in inside),
        ))
    return clusters, rules


# --------------------------------------------------------------------------
# Validity: finite coordinates, ordered boxes
# --------------------------------------------------------------------------
def _finite(*vals: float) -> bool:
    return all(math.isfinite(v) for v in vals)


def _box_ok(b: Any) -> bool:
    return len(b) == 4 and _finite(*b)


def _norm(b: Any) -> BBoxT:
    x0, x1 = sorted((float(b[0]), float(b[2])))
    y0, y1 = sorted((float(b[1]), float(b[3])))
    return (x0, y0, x1, y1)


def _line_ok(ln: Any) -> bool:
    if not (_box_ok(ln.bbox) and _finite(*ln.dir, ln.baseline_y)):
        return False
    for sp in ln.spans:
        if not (_box_ok(sp.bbox) and _finite(*sp.origin)):
            return False
        if not all(_box_ok(ch.bbox) for ch in sp.chars):
            return False
    return True


def _sanitize(pa: PageAtoms) -> int:
    """Drop atoms with a non-finite coordinate, normalize inverted boxes; # dropped."""
    dropped = 0
    lines, bad_lines = [], set()
    for ln in pa.lines:
        if not _line_ok(ln):
            bad_lines.add(ln.id)
            dropped += 1
            continue
        ln.bbox = _norm(ln.bbox)
        for sp in ln.spans:
            sp.bbox = _norm(sp.bbox)
            for ch in sp.chars:
                ch.bbox = _norm(ch.bbox)
        lines.append(ln)
    words = []
    for w in pa.words:
        if w.line_id in bad_lines or not _box_ok(w.bbox):
            dropped += 1
            continue
        w.bbox = _norm(w.bbox)
        words.append(w)
    links = []
    for lk in pa.links:
        if not _box_ok(lk.bbox):
            dropped += 1
            continue
        lk.bbox = _norm(lk.bbox)
        if lk.dest_point is not None and not _finite(*lk.dest_point):
            lk.dest_point = None
        links.append(lk)
    images = []
    for im in pa.images:
        if not _box_ok(im.bbox):
            dropped += 1
            continue
        im.bbox = _norm(im.bbox)
        images.append(im)
    drawings = []
    for dc in pa.drawings:
        if not _box_ok(dc.bbox):
            dropped += 1
            continue
        dc.bbox = _norm(dc.bbox)
        drawings.append(dc)
    rules = []
    for r in pa.rules:
        if not _finite(r.x0, r.y0, r.x1, r.y1, r.width):
            dropped += 1
            continue
        r.x0, r.y0, r.x1, r.y1 = _norm((r.x0, r.y0, r.x1, r.y1))
        rules.append(r)
    pa.lines, pa.words, pa.links = lines, words, links
    pa.images, pa.drawings, pa.rules = images, drawings, rules
    pa.dropped_atoms = dropped
    return dropped


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(HASH_CHUNK):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
@pdf_locked
def extract(pdf_path: str | PathLike[str],
            provider: TextLayerProvider | None = None) -> DocAtoms:
    """All atoms of `pdf_path`; text from `provider` (default `NativeTextLayer()`)."""
    path = Path(pdf_path)
    sha = _sha256(path)
    provider = provider if provider is not None else NativeTextLayer()
    # pin PyMuPDF's global quad-correction setting for the whole run (incl. the provider)
    with pinned_quad_corrections():
        return _extract(path, sha, provider)


def _extract(path: Path, sha: str, provider: TextLayerProvider) -> DocAtoms:
    pages: list[PageAtoms] = provider.pages(path)
    with pymupdf.open(path) as doc:
        if len(pages) != doc.page_count:
            raise ValueError(f"provider {provider.name!r} returned {len(pages)} pages, "
                             f"PDF has {doc.page_count}")
        for pa, page in zip(pages, doc):
            pa.links = page_links(doc, page)
            pa.images = page_images(page)
            pa.drawings, pa.rules = page_drawings(page)
            _sanitize(pa)
        toc = [(int(lvl), str(title), int(pg) - 1 if int(pg) > 0 else -1)
               for lvl, title, pg, *_ in doc.get_toc(simple=True)]
        meta = dict(doc.metadata or {})
    return DocAtoms(path=str(path), sha256=sha, pages=pages, toc=toc, pdf_metadata=meta)
