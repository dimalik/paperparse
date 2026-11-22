"""Model profiles: the model-specific assumptions of the pipeline, stated in one YAML.

A profile is NOT wired into ``LLMClient`` or ``Config`` (the core is frozen); it states what
the pipeline assumes today so that :mod:`paperparse_ext.swapcheck` can test whether a new
model honours those assumptions, and it generates the bench ``--config`` YAML for a swap.
See docs/DESIGN-retrieval-deploy-escalation-20261120.md §2.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from paperparse.config import Config

__all__ = [
    "ThinkingProfile", "BBoxProfile", "SamplingProfile", "BaselineProfile", "ModelProfile",
    "load_profile", "bench_config", "write_bench_config", "build_body",
]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ThinkingProfile(_Model):
    mode: Literal["chat_template_kwargs", "always_on", "none"] = "chat_template_kwargs"
    kwarg: str = "enable_thinking"
    leak_markers: list[str] = Field(default_factory=lambda: ["<think>", "</think>"])


class BBoxProfile(_Model):
    field: str = "bbox_2d"
    scale: Literal["0-1", "0-1000", "pixel"] = "0-1000"


class SamplingProfile(_Model):
    temperature: float = 0.0
    top_p: float = 0.95
    top_k: int = 20
    seed: int = 0


class BaselineProfile(_Model):
    secs_per_page: float | None = None
    image_tokens_page_144dpi: int | None = None


class ModelProfile(_Model):
    tag: str  # equals Config.llm.model_tag (the LLM cache key)
    family: str
    served_by: Literal["llamacpp"] = "llamacpp"
    gguf: str | None = None
    mmproj: str | None = None
    license: str | None = None
    thinking: ThinkingProfile = Field(default_factory=ThinkingProfile)
    bbox: BBoxProfile = Field(default_factory=BBoxProfile)
    sampling: SamplingProfile = Field(default_factory=SamplingProfile)
    n_ctx_slot_min: int | None = None
    baseline: BaselineProfile = Field(default_factory=BaselineProfile)
    config_overrides: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


def load_profile(path: str | Path) -> ModelProfile:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return ModelProfile.model_validate(data)


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def bench_config(profile: ModelProfile) -> dict:
    """``config_overrides`` deep-merged with ``{"llm": {"model_tag": tag}}`` (the tag wins),
    validated as a ``paperparse.config.Config``. Raises ``ValueError`` naming the tag."""
    cfg = _deep_merge(profile.config_overrides, {"llm": {"model_tag": profile.tag}})
    try:
        Config.model_validate(cfg)
    except ValidationError as e:
        raise ValueError(
            f"profile {profile.tag!r}: config_overrides is not a valid paperparse Config "
            f"fragment: {e}") from e
    return cfg


def write_bench_config(profile: ModelProfile, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(bench_config(profile), sort_keys=True), encoding="utf-8")
    return p


def build_body(profile: ModelProfile, messages: list[dict], *, think: bool, max_tokens: int,
               json_schema: dict | None) -> dict:
    """The request body ``LLMClient._body`` would send, with sampling and the thinking switch
    taken from the profile and ``cache_prompt=False``."""
    s = profile.sampling
    body: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": s.temperature,
        "top_p": s.top_p,
        "top_k": s.top_k,
        "seed": s.seed,
        "cache_prompt": False,
        "reasoning_format": "deepseek",
    }
    if profile.thinking.mode == "chat_template_kwargs":
        body["chat_template_kwargs"] = {profile.thinking.kwarg: think}
    if json_schema is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "out", "schema": json_schema},
        }
    return body
