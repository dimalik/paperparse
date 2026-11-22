"""PKG-20261120-R2: ModelProfile, bench config generation and request bodies."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from paperparse.config import Config
from paperparse.llm.client import LLMClient
from paperparse_ext.profiles import (
    ModelProfile, bench_config, build_body, load_profile, write_bench_config,
)

REPO = Path(__file__).resolve().parents[1]
QWEN = REPO / "profiles" / "qwen3.8-27b-q4kxl.yaml"
MESSAGES = [{"role": "user", "content": "hi"}]
SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}


def test_reference_profile_loads_and_bench_config_validates():
    p = load_profile(QWEN)
    assert p.tag == "qwen3.8-27b-q4kxl"
    assert p.thinking.mode == "chat_template_kwargs" and p.thinking.kwarg == "enable_thinking"
    assert p.bbox.scale == "0-1000" and p.bbox.field == "bbox_2d"
    assert p.baseline.secs_per_page == 11.7
    cfg = Config.model_validate(bench_config(p))
    assert cfg.llm.model_tag == p.tag


def test_reference_tag_is_current_default_model_tag():
    assert load_profile(QWEN).tag == Config().llm.model_tag


def test_bench_config_tag_wins_over_overrides():
    p = ModelProfile(tag="new-model", family="x",
                     config_overrides={"llm": {"model_tag": "other"}})
    assert bench_config(p)["llm"]["model_tag"] == "new-model"


def test_bench_config_rejects_invalid_fragment():
    p = ModelProfile(tag="bad-tag", family="x", config_overrides={"nope": 1})
    with pytest.raises(ValueError, match="bad-tag"):
        bench_config(p)


def test_profile_forbids_extra_keys():
    with pytest.raises(ValidationError):
        ModelProfile.model_validate({"tag": "t", "family": "f", "unknown": 1})
    with pytest.raises(ValidationError):
        ModelProfile.model_validate({"tag": "t", "family": "f", "thinking": {"bogus": 1}})


def test_write_bench_config_roundtrip(tmp_path):
    p = load_profile(QWEN)
    path = write_bench_config(p, tmp_path / "sub" / "bench-config.yaml")
    data = yaml.safe_load(path.read_text())
    assert data == bench_config(p)
    assert Config.model_validate(data).llm.model_tag == p.tag


@pytest.mark.parametrize("think", [True, False])
@pytest.mark.parametrize("schema", [None, SCHEMA])
def test_build_body_matches_llmclient(think, schema):
    p = load_profile(QWEN)
    ours = build_body(p, MESSAGES, think=think, max_tokens=77, json_schema=schema)
    core = LLMClient._body(MESSAGES, think=think, max_tokens=77, temperature=0.0,
                           json_schema=schema, cache_prompt=False)
    assert ours == core


@pytest.mark.parametrize("mode", ["always_on", "none"])
def test_build_body_without_kwargs_switch(mode):
    p = ModelProfile(tag="t", family="f", thinking={"mode": mode})
    body = build_body(p, MESSAGES, think=True, max_tokens=5, json_schema=None)
    assert "chat_template_kwargs" not in body
    assert body["cache_prompt"] is False


def test_build_body_custom_kwarg_and_sampling():
    p = ModelProfile(tag="t", family="f", thinking={"kwarg": "thinking"},
                     sampling={"temperature": 0.7, "top_p": 0.8, "top_k": 40, "seed": 3})
    body = build_body(p, MESSAGES, think=False, max_tokens=5, json_schema=None)
    assert body["chat_template_kwargs"] == {"thinking": False}
    assert (body["temperature"], body["top_p"], body["top_k"], body["seed"]) == (0.7, 0.8, 40, 3)
