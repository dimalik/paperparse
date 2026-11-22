"""Dry-run cost estimate of escalation requests (design §4.5). No provider is contacted."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from .pricing import PriceBook, image_tokens, price_for, resolve
from .models import EscalationRequest, Money, NonNegInt, Task, canonical_json

__all__ = ["EstimateConfig", "RequestEstimate", "Estimate", "estimate"]


class EstimateConfig(BaseModel, extra="forbid"):
    prompt_overhead_tokens: NonNegInt = 500
    chars_per_token: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 4.0
    output_tokens: dict[Task, NonNegInt] = {"page_transcribe": 3000, "table_grid": 2000,
                                      "equation_latex": 600}


class RequestEstimate(BaseModel, extra="forbid"):
    request_id: str
    input_tokens: NonNegInt
    output_tokens: NonNegInt
    cost_usd: Money


class Estimate(BaseModel, extra="forbid"):
    provider: str
    model: str
    mode: Literal["batch", "sync"]
    on: date
    requests: list[RequestEstimate]
    input_tokens: NonNegInt
    output_tokens: NonNegInt
    total_usd: Money
    verified: bool


def estimate(requests: Sequence[EscalationRequest], model: str, *,
             mode: Literal["batch", "sync"] = "batch", on: date, book: PriceBook,
             cfg: EstimateConfig = EstimateConfig()) -> Estimate:
    provider, bare = resolve(book, model)
    entry = price_for(book, provider, bare, on)
    if mode == "batch":
        if entry.batch_in_usd_per_mtok is None or entry.batch_out_usd_per_mtok is None:
            raise ValueError(f"{entry.name} has no batch prices")
        p_in, p_out = entry.batch_in_usd_per_mtok, entry.batch_out_usd_per_mtok
    else:
        p_in, p_out = entry.in_usd_per_mtok, entry.out_usd_per_mtok

    per: list[RequestEstimate] = []
    for r in requests:
        chars = len(r.text_layer) + len(canonical_json(r.local_output))
        n_in = (sum(image_tokens(entry.image, i.width_px, i.height_px) for i in r.images)
                + math.ceil(chars / cfg.chars_per_token) + cfg.prompt_overhead_tokens)
        n_out = cfg.output_tokens[r.task]
        per.append(RequestEstimate(request_id=r.request_id, input_tokens=n_in,
                                   output_tokens=n_out,
                                   cost_usd=(n_in * p_in + n_out * p_out) / 1e6))
    return Estimate(provider=provider, model=bare, mode=mode, on=on, requests=per,
                    input_tokens=sum(x.input_tokens for x in per),
                    output_tokens=sum(x.output_tokens for x in per),
                    total_usd=sum(x.cost_usd for x in per), verified=entry.verified)
