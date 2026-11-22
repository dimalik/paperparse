"""Pure geometry helpers on BBox tuples ``(x0, y0, x1, y1)`` (PDF points, top-left origin)."""

from __future__ import annotations

from paperparse.model import BBox

__all__ = [
    "area", "union", "intersect", "iou", "contains", "coverage", "h_overlap", "v_overlap",
    "center", "expand", "clip", "to_norm1000", "from_norm1000",
]


def area(b: BBox) -> float:
    """Area; 0.0 for degenerate or inverted boxes."""
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def union(*boxes: BBox) -> BBox:
    """Smallest box containing all `boxes` (at least one required)."""
    if not boxes:
        raise ValueError("union() needs at least one box")
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def intersect(a: BBox, b: BBox) -> BBox | None:
    """Intersection box, or None when it has zero area (disjoint or only touching)."""
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def iou(a: BBox, b: BBox) -> float:
    """Intersection over union; 0.0 when either area is 0."""
    aa, ab = area(a), area(b)
    if aa <= 0 or ab <= 0:
        return 0.0
    i = intersect(a, b)
    if i is None:
        return 0.0
    ai = area(i)
    return ai / (aa + ab - ai)


def contains(outer: BBox, inner: BBox, tol: float = 0.0) -> bool:
    """True when `inner` lies inside `outer` grown by `tol` on every side."""
    return (inner[0] >= outer[0] - tol and inner[1] >= outer[1] - tol
            and inner[2] <= outer[2] + tol and inner[3] <= outer[3] + tol)


def coverage(inner: BBox, outer: BBox) -> float:
    """area(inner ∩ outer) / area(inner); 0.0 when area(inner) is 0."""
    ai = area(inner)
    if ai <= 0:
        return 0.0
    i = intersect(inner, outer)
    return 0.0 if i is None else area(i) / ai


def _overlap_ratio(a0: float, a1: float, b0: float, b1: float) -> float:
    ov = min(a1, b1) - max(a0, b0)
    smaller = min(a1 - a0, b1 - b0)
    if ov <= 0 or smaller <= 0:
        return 0.0
    return ov / smaller


def h_overlap(a: BBox, b: BBox) -> float:
    """Horizontal overlap length / the smaller width; 0.0 if no overlap."""
    return _overlap_ratio(a[0], a[2], b[0], b[2])


def v_overlap(a: BBox, b: BBox) -> float:
    """Vertical overlap length / the smaller height; 0.0 if no overlap."""
    return _overlap_ratio(a[1], a[3], b[1], b[3])


def center(b: BBox) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def expand(b: BBox, *, frac: float = 0.0, pt: float = 0.0) -> BBox:
    """Grow each side by `frac` x the box's width (x) / height (y), plus `pt`."""
    dx = frac * (b[2] - b[0]) + pt
    dy = frac * (b[3] - b[1]) + pt
    return (b[0] - dx, b[1] - dy, b[2] + dx, b[3] + dy)


def clip(b: BBox, page_bbox: BBox) -> BBox:
    """Clamp every coordinate into `page_bbox` (may yield a zero-area box)."""
    px0, py0, px1, py1 = page_bbox

    def cx(v: float) -> float:
        return min(max(v, px0), px1)

    def cy(v: float) -> float:
        return min(max(v, py0), py1)

    return (cx(b[0]), cy(b[1]), cx(b[2]), cy(b[3]))


def to_norm1000(b: BBox, page_w: float, page_h: float) -> tuple[int, int, int, int]:
    """Points -> integers normalized to 0..1000 (rounded, clamped)."""

    def n(v: float, size: float) -> int:
        return min(1000, max(0, round(v / size * 1000)))

    return (n(b[0], page_w), n(b[1], page_h), n(b[2], page_w), n(b[3], page_h))


def from_norm1000(box: tuple[float, float, float, float], page_w: float,
                  page_h: float) -> BBox:
    """0..1000-normalized coordinates -> points."""
    return (box[0] * page_w / 1000.0, box[1] * page_h / 1000.0,
            box[2] * page_w / 1000.0, box[3] * page_h / 1000.0)
