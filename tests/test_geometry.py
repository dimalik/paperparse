"""Tests for geometry helpers (PKG-02)."""

from __future__ import annotations

import random

import pytest

from paperparse.geometry import (
    area, center, clip, contains, coverage, expand, from_norm1000, h_overlap, intersect, iou,
    to_norm1000, union, v_overlap,
)

A = (0.0, 0.0, 10.0, 10.0)
B = (5.0, 5.0, 15.0, 15.0)
FAR = (20.0, 20.0, 30.0, 30.0)
ZERO = (0.0, 0.0, 0.0, 0.0)


def test_area():
    assert area(A) == 100.0 and area(ZERO) == 0.0 and area((5, 5, 1, 1)) == 0.0


def test_union():
    assert union(A, B, FAR) == (0, 0, 30, 30)
    assert union(A) == A
    with pytest.raises(ValueError):
        union()


def test_intersect():
    assert intersect(A, B) == (5, 5, 10, 10)
    assert intersect(A, FAR) is None
    assert intersect(A, (10, 0, 20, 10)) is None  # touching edge


def test_iou():
    assert iou(A, A) == 1.0
    assert iou(A, FAR) == 0.0
    assert iou(ZERO, ZERO) == 0.0 and iou(A, ZERO) == 0.0
    assert iou(A, B) == pytest.approx(25 / 175)


def test_contains():
    assert contains(A, (1, 1, 9, 9))
    assert contains(A, A)
    assert not contains(A, B)
    assert not contains(A, (-0.5, 0, 10, 10))
    assert contains(A, (-0.5, 0, 10, 10), tol=1.0)


def test_coverage():
    assert coverage((1, 1, 9, 9), A) == 1.0
    assert coverage(B, A) == 0.25
    assert coverage(FAR, A) == 0.0
    assert coverage(ZERO, A) == 0.0


def test_overlaps():
    assert h_overlap(A, (5, 100, 25, 110)) == 0.5  # overlap 5 / smaller width 10
    assert v_overlap(A, (100, 8, 110, 9)) == 1.0  # fully within: overlap 1 / smaller 1
    assert h_overlap(A, FAR) == 0.0 and v_overlap(A, FAR) == 0.0
    assert h_overlap(A, (10, 0, 20, 10)) == 0.0


def test_center_expand_clip():
    assert center(A) == (5.0, 5.0)
    assert expand(A, pt=2) == (-2, -2, 12, 12)
    assert expand((0, 0, 10, 20), frac=0.1) == (-1, -2, 11, 22)
    assert expand((0, 0, 10, 20), frac=0.1, pt=1) == (-2, -3, 12, 23)
    assert expand(A) == A
    page = (0, 0, 612, 792)
    assert clip((-5, 10, 700, 800), page) == (0, 10, 612, 792)
    assert clip((700, 800, 900, 900), page) == (612, 792, 612, 792)


def test_norm1000():
    assert to_norm1000((0, 0, 612, 792), 612, 792) == (0, 0, 1000, 1000)
    assert to_norm1000((-10, -10, 700, 900), 612, 792) == (0, 0, 1000, 1000)
    assert all(isinstance(v, int) for v in to_norm1000(B, 612, 792))
    assert from_norm1000((0, 0, 1000, 1000), 612, 792) == (0, 0, 612, 792)


def test_norm1000_roundtrip_within_1pt():
    rng = random.Random(0)
    for _ in range(500):
        x0, x1 = sorted(rng.uniform(0, 612) for _ in range(2))
        y0, y1 = sorted(rng.uniform(0, 792) for _ in range(2))
        back = from_norm1000(to_norm1000((x0, y0, x1, y1), 612, 792), 612, 792)
        assert all(abs(a - b) <= 1.0 for a, b in zip(back, (x0, y0, x1, y1)))
