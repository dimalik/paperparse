"""Dated price book of escalation models and image-token rules (design §4.5).

Prices live in ``profiles/escalation-pricing.yaml``; nothing here is looked up online.
"""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, model_validator

from .models import Money

__all__ = ["ImageTokenRule", "PriceEntry", "PriceBook", "UnknownModel", "NoValidPrice",
           "DEFAULT_PRICEBOOK", "load_pricebook", "resolve", "price_for", "image_tokens"]

DEFAULT_PRICEBOOK = Path(__file__).resolve().parents[3] / "profiles" / "escalation-pricing.yaml"


class UnknownModel(KeyError):
    pass


class NoValidPrice(LookupError):
    pass


class ImageTokenRule(BaseModel, extra="forbid"):
    method: Literal["patch", "fixed"]
    patch: int | None = None
    max_tokens: int | None = None
    max_side_px: int | None = None
    tokens: int | None = None

    @model_validator(mode="after")
    def _check(self) -> ImageTokenRule:
        if self.method == "fixed" and self.tokens is None:
            raise ValueError("fixed image rule needs 'tokens'")
        if self.method == "patch" and (self.patch is None or self.patch < 1):
            raise ValueError("patch image rule needs 'patch' >= 1")
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if self.tokens is not None and self.tokens < 0:
            raise ValueError("tokens must be >= 0")
        if self.max_side_px is not None and self.max_side_px < 1:
            raise ValueError("max_side_px must be >= 1")
        return self


class PriceEntry(BaseModel, extra="forbid"):
    provider: str
    model: str
    in_usd_per_mtok: Money
    out_usd_per_mtok: Money
    batch_in_usd_per_mtok: Money | None
    batch_out_usd_per_mtok: Money | None
    image: ImageTokenRule
    valid_from: date | None = None
    valid_to: date | None = None  # inclusive
    verified: bool
    note: str = ""

    @property
    def name(self) -> str:
        return f"{self.provider}/{self.model}"

    def valid_on(self, on: date) -> bool:
        return ((self.valid_from is None or self.valid_from <= on)
                and (self.valid_to is None or on <= self.valid_to))


class PriceBook(BaseModel, extra="forbid"):
    as_of: date
    aliases: dict[str, str]
    entries: list[PriceEntry]

    @model_validator(mode="after")
    def _no_overlap(self) -> PriceBook:
        lo, hi = date.min, date.max
        for i, a in enumerate(self.entries):
            for b in self.entries[i + 1:]:
                if (a.provider, a.model) != (b.provider, b.model):
                    continue
                if (a.valid_from or lo) <= (b.valid_to or hi) and \
                        (b.valid_from or lo) <= (a.valid_to or hi):
                    raise ValueError(f"overlapping price windows for {a.name}")
        return self


def load_pricebook(path: Path | None = None) -> PriceBook:
    p = Path(path) if path is not None else DEFAULT_PRICEBOOK
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    return PriceBook.model_validate(data)


def _known(book: PriceBook) -> list[str]:
    names = sorted(book.aliases)
    for e in book.entries:
        if e.name not in names:
            names.append(e.name)
    return names


def resolve(book: PriceBook, name: str) -> tuple[str, str]:
    """Alias or ``provider/model`` -> (provider, model)."""
    full = book.aliases.get(name, name)
    if "/" in full:
        provider, model = full.split("/", 1)
        if any(e.provider == provider and e.model == model for e in book.entries):
            return provider, model
    raise UnknownModel(f"unknown model {name!r}; known: {', '.join(_known(book))}")


def price_for(book: PriceBook, provider: str, model: str, on: date) -> PriceEntry:
    entries = [e for e in book.entries if e.provider == provider and e.model == model]
    if not entries:
        raise UnknownModel(f"unknown model {provider}/{model}; known: "
                           f"{', '.join(_known(book))}")
    valid = [e for e in entries if e.valid_on(on)]
    if not valid:
        raise NoValidPrice(f"no valid price for {provider}/{model} on {on.isoformat()}")
    return valid[0]


def _patch_count(w: int, h: int, patch: int) -> int:
    return math.ceil(w / patch) * math.ceil(h / patch)


def image_tokens(rule: ImageTokenRule, width_px: int, height_px: int) -> int:
    if rule.method == "fixed":
        assert rule.tokens is not None
        return rule.tokens
    assert rule.patch is not None
    w, h = width_px, height_px
    if rule.max_side_px is not None and max(w, h) > rule.max_side_px:
        s = rule.max_side_px / max(w, h)
        w, h = max(1, math.floor(w * s)), max(1, math.floor(h * s))
    tokens = _patch_count(w, h, rule.patch)
    if rule.max_tokens is not None:
        while tokens > rule.max_tokens:
            s = math.sqrt(rule.max_tokens / tokens)
            w, h = max(1, math.floor(w * s)), max(1, math.floor(h * s))
            tokens = _patch_count(w, h, rule.patch)
    return tokens
