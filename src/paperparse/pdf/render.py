"""Page and crop rendering to PNG (DESIGN §4).

Images are in the rotated page space (``page.rect``), the space of all atoms.
Both functions validate the requested dpi (`DPI_MIN` … `DPI_MAX`, else ValueError) and
lower it when needed so that the image has at most `max_pixels` pixels; the dpi
actually used is returned as the last element of the result.
"""

from __future__ import annotations

import math
from os import PathLike

import pymupdf

from paperparse.geometry import clip, expand
from paperparse.pdf import pdf_locked
from paperparse.model import BBox

__all__ = ["render_page", "render_crop", "DPI_MIN", "DPI_MAX", "MAX_PIXELS"]

DPI_MIN = 36
DPI_MAX = 600
MAX_PIXELS = 20_000_000


def _check_dpi(dpi: float) -> None:
    if not (isinstance(dpi, (int, float)) and math.isfinite(dpi)
            and DPI_MIN <= dpi <= DPI_MAX):
        raise ValueError(f"dpi must be within {DPI_MIN}…{DPI_MAX}, got {dpi!r}")


def _fit_zoom(rect: pymupdf.Rect, zoom: float, max_pixels: int,
              max_side_px: int | None = None) -> float:
    """Largest zoom <= `zoom` whose pixel rect of `rect` respects both caps."""
    if max_pixels < 1:
        raise ValueError(f"max_pixels must be >= 1, got {max_pixels!r}")
    w, h = rect.width, rect.height
    if w * h * zoom * zoom > max_pixels:
        zoom = math.sqrt(max_pixels / (w * h))
    if max_side_px is not None and max(w, h) * zoom > max_side_px:
        zoom = max_side_px / max(w, h)
    # MuPDF rounds the pixel rect outward; shrink until it fits.
    for _ in range(200):
        ir = (rect * pymupdf.Matrix(zoom, zoom)).irect
        ok = ir.width * ir.height <= max_pixels
        if max_side_px is not None:
            ok = ok and max(ir.width, ir.height) <= max_side_px
        if ok:
            break
        zoom *= 0.995
    return zoom


@pdf_locked
def render_page(pdf_path: str | PathLike[str], page: int, dpi: int = 144,
                max_pixels: int = MAX_PIXELS
                ) -> tuple[bytes, tuple[int, int], float]:
    """PNG bytes of the whole page, its pixel size (w, h), and the dpi used.

    The dpi is lowered when needed so that w × h <= `max_pixels`.
    ValueError if `dpi` is outside `DPI_MIN` … `DPI_MAX`.
    """
    _check_dpi(dpi)
    with pymupdf.open(pdf_path) as doc:
        pg = doc[page]
        zoom = dpi / 72.0
        fitted = _fit_zoom(pg.rect, zoom, max_pixels)
        if fitted == zoom:
            pix = pg.get_pixmap(dpi=dpi)
            used = float(dpi)
        else:
            pix = pg.get_pixmap(matrix=pymupdf.Matrix(fitted, fitted))
            used = fitted * 72.0
        return pix.tobytes("png"), (pix.width, pix.height), used


@pdf_locked
def render_crop(pdf_path: str | PathLike[str], page: int, bbox: BBox, dpi: int = 200,
                pad_pt: float = 4, max_side_px: int = 1600,
                max_pixels: int = MAX_PIXELS
                ) -> tuple[bytes, tuple[int, int], BBox, float]:
    """PNG of `bbox` padded by `pad_pt` and clipped to the page.

    The dpi is lowered when needed so that the longer pixel side is <= `max_side_px`
    and w × h <= `max_pixels`. Returns (png, (w, h), padded-and-clipped bbox, dpi used).
    ValueError if that bbox is empty or `dpi` is outside `DPI_MIN` … `DPI_MAX`.
    """
    _check_dpi(dpi)
    with pymupdf.open(pdf_path) as doc:
        pg = doc[page]
        r = pg.rect
        box = clip(expand(bbox, pt=pad_pt), (r.x0, r.y0, r.x1, r.y1))
        rect = pymupdf.Rect(*box)
        if rect.is_empty:
            raise ValueError(f"crop {bbox} is empty after clipping to page {page}")
        zoom = _fit_zoom(rect, dpi / 72.0, max_pixels, max_side_px)
        pix = pg.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=rect)
        return pix.tobytes("png"), (pix.width, pix.height), box, zoom * 72.0
