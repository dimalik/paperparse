"""Tests for paperparse.pdf.render — package 04."""

from __future__ import annotations

import io

import pytest
from PIL import Image

import pymupdf

from paperparse.pdf.render import DPI_MAX, DPI_MIN, MAX_PIXELS, render_crop, render_page

PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _size(png: bytes) -> tuple[int, int]:
    assert png.startswith(PNG_SIG)
    with Image.open(io.BytesIO(png)) as im:
        return im.size


@pytest.mark.needs_paper
def test_render_page_attention(attention_pdf) -> None:
    png, size, dpi = render_page(attention_pdf, 0, 144)
    assert size == (1224, 1584) and dpi == 144
    assert _size(png) == size


def test_render_page_dpi(synth_single) -> None:
    path, _ = synth_single
    png, size, dpi = render_page(path, 0, 72)
    assert size == (612, 792) == _size(png)
    assert dpi == 72


def test_render_crop_clips_and_pads(synth_two_col) -> None:
    path, _ = synth_two_col
    png, size, box, dpi = render_crop(path, 0, (-10.0, 20.0, 100.0, 60.0), dpi=144)
    assert dpi == pytest.approx(144)
    assert box == (0.0, 16.0, 104.0, 64.0)
    assert _size(png) == size
    assert abs(size[0] - 104 * 2) <= 1 and abs(size[1] - 48 * 2) <= 1


def test_render_crop_max_side(synth_two_col) -> None:
    path, _ = synth_two_col
    png, size, box, dpi = render_crop(path, 1, (0.0, 0.0, 612.0, 792.0), dpi=200,
                                      max_side_px=1600)
    assert dpi < 200 and abs(dpi / 72 * 792 - max(size)) <= 2
    assert box == (0.0, 0.0, 612.0, 792.0)
    assert max(size) <= 1600 and max(size) >= 1590
    assert _size(png) == size
    _, small, _, _ = render_crop(path, 1, (100.0, 100.0, 200.0, 150.0), dpi=200, max_side_px=50)
    assert max(small) <= 50


@pytest.mark.needs_paper
def test_render_crop_attention(attention_pdf) -> None:
    png, size, box, _ = render_crop(attention_pdf, 2, (190.0, 70.0, 420.0, 400.0))
    assert max(size) <= 1600 and box == (186.0, 66.0, 424.0, 404.0)
    assert _size(png) == size


def test_render_crop_empty_raises(synth_single) -> None:
    path, _ = synth_single
    with pytest.raises(ValueError):
        render_crop(path, 0, (700.0, 900.0, 800.0, 1000.0), pad_pt=0)


# ---------------------------------------------------------------- bounds (package 41)

@pytest.fixture(scope="module")
def huge_pdf(tmp_path_factory):
    path = tmp_path_factory.mktemp("huge") / "huge.pdf"
    doc = pymupdf.open()
    doc.new_page(width=5000, height=5000)
    doc.new_page(width=200, height=100)
    doc[0].draw_rect(pymupdf.Rect(100, 100, 4900, 4900), fill=(0, 0, 0), color=None)
    doc.save(path)
    doc.close()
    return path


def test_render_page_pixel_cap(huge_pdf) -> None:
    png, (w, h), dpi = render_page(huge_pdf, 0, 300)
    assert w * h <= 20_000_000 == MAX_PIXELS
    assert dpi < 300 and dpi == pytest.approx(72 * (20_000_000 ** 0.5) / 5000, rel=0.01)
    assert abs(w - 5000 * dpi / 72) <= 2 and abs(h - 5000 * dpi / 72) <= 2
    assert _size(png) == (w, h)


def test_render_page_custom_pixel_cap(huge_pdf) -> None:
    _, (w, h), dpi = render_page(huge_pdf, 1, 144, max_pixels=10_000)
    assert w * h <= 10_000 and dpi < 144
    assert w * h >= 9_000  # lowered only as much as needed
    _, size, dpi = render_page(huge_pdf, 1, 144, max_pixels=400 * 200)
    assert size == (400, 200) and dpi == 144  # exactly at the cap: unchanged


def test_render_crop_pixel_cap(huge_pdf) -> None:
    _, (w, h), box, dpi = render_crop(huge_pdf, 0, (0.0, 0.0, 5000.0, 5000.0), dpi=300,
                                      max_side_px=100_000, max_pixels=1_000_000)
    assert w * h <= 1_000_000 and dpi < 300
    assert box == (0.0, 0.0, 5000.0, 5000.0)


@pytest.mark.parametrize("dpi", [10, 35, 601, 5000, 0, -72, float("nan"), float("inf")])
def test_render_dpi_out_of_range(synth_single, dpi) -> None:
    path, _ = synth_single
    with pytest.raises(ValueError):
        render_page(path, 0, dpi)
    with pytest.raises(ValueError):
        render_crop(path, 0, (10.0, 10.0, 100.0, 100.0), dpi=dpi)


@pytest.mark.parametrize("dpi", [DPI_MIN, DPI_MAX])
def test_render_dpi_range_inclusive(huge_pdf, dpi) -> None:
    _, size, used = render_page(huge_pdf, 1, dpi)  # 200 x 100 pt
    assert used == dpi
    assert abs(size[0] - 200 * dpi / 72) <= 1 and abs(size[1] - 100 * dpi / 72) <= 1


def test_render_letter_600dpi_capped(synth_single) -> None:
    path, _ = synth_single
    _, (w, h), used = render_page(path, 0, 600)  # 5100 x 6600 px uncapped
    assert w * h <= MAX_PIXELS and w * h >= 0.99 * MAX_PIXELS
    assert used == pytest.approx(72 * (MAX_PIXELS / (612 * 792)) ** 0.5, rel=0.01)
