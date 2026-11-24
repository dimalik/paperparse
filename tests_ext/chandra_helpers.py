"""Shared helpers for the Chandra pipeline tests (synthetic pages + recorded transcripts)."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from paperparse_ext.chandra.ocr import PageResult, parse_native

W114 = Path("/home/dimi/dev/paperparse-recovery/pkg114-work")
RAW = W114 / "raw/chandra-2"
FOLD_PDFS = W114 / "folds/pdfs"
BENCH_PDFS = Path("/home/dimi/dev/paperparse-recovery/pkg108-work/data/bench_data/pdfs")


def div(label: str, bbox: tuple, html: str) -> str:
    return f'<div data-bbox="{bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}" data-label="{label}">\n{html}\n</div>\n'


def page(native: str, page: int = 0, w: float = 1000.0, h: float = 1000.0) -> PageResult:
    """A PageResult on a 1000x1000 pt page, so Chandra's 0-1000 bboxes equal PDF points."""
    r = PageResult(page, w, h, native, cached=True)
    r.chunks = parse_native(native, w, h)
    return r


def make_pdf(path: Path, pages: list[list[tuple[float, float, str]]], size=(1000, 1000)) -> Path:
    """Each page: list of (x, y_baseline, text) lines; fontsize 10, Helvetica (Latin-1 accents ok)."""
    d = pymupdf.open()
    for lines in pages:
        p = d.new_page(width=size[0], height=size[1])
        for x, y, t in lines:
            p.insert_text((x, y), t, fontsize=10, fontname="helv")
    d.save(path)
    return path
