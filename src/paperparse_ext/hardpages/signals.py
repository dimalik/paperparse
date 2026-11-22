"""Data models of a flagged item and its reasons."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

__all__ = ["Reason", "FlagItem"]


class Reason(BaseModel, extra="forbid"):
    code: str
    detail: str
    value: float | None = None


class FlagItem(BaseModel, extra="forbid"):
    item_id: str                    # "eq-002" | "tbl-01" | "page-002"
    kind: Literal["equation", "table", "page"]
    page: int
    target_id: str | None           # the Equation/Table id; None for page items
    bbox: tuple[float, float, float, float] | None  # None for page items, zero-area boxes
    difficulty: list[Reason]
    importance: list[Reason]
    priority: Literal["high", "normal", "low"]
