"""Tests for Config (PKG-02, PKG-30; DESIGN §14, §26, §32)."""

from __future__ import annotations

import subprocess
import sys

import pytest
from pydantic import BaseModel, ValidationError

from paperparse.config import Config, LayoutConfig


def test_defaults():
    c = Config()
    assert c.llm.base_url == "http://localhost:9931"
    assert c.llm.model_tag == "qwen3.8-27b-q4kxl"
    assert c.llm.cache_dir == "cache/llm" and c.llm.cache_mode == "rw"
    assert c.llm.max_concurrency == 1
    assert c.use_llm is True
    assert (c.layout_dpi, c.equation_dpi) == (144, 200)
    assert not hasattr(c, "table_dpi")
    assert c.role_policy == "vlm" and c.order_policy == "vlm"
    assert c.page_layout.model_dump() == {
        "variant": "prior=role+order", "output": "per_block", "protect_conf": 0.9,
        "hybrid_conf": 0.6, "max_missing_frac": 0.2, "max_blocks_per_call": 120,
        "text_head_chars": 70, "text_tail_chars": 40, "max_tokens_base": 800,
        "max_tokens_per_block": 24, "runin": True, "heading_policy": "vlm",
        "runin_extent": "vlm", "caption_policy": "adjudicate"}
    assert c.second_pass.model_dump() == {
        "enabled": True, "order_check": True, "role_check": True, "disagree_conf": 0.6,
        "dpi": 200, "crop_margin_frac": 0.15, "max_regions_per_page": 2,
        "max_calls_per_paper": 30}
    assert c.tables.model_dump() == {
        "page_dpi": 200, "max_cell_lines": 4, "consistency_check": True, "agree_frac": 0.95,
        "verify_page_dpi": 250, "crop_margin_frac": 0.08, "crop_dpi": 250,
        "body_word_frac": 0.6, "truncation_retry": "double", "output": "cells",
        "invalid_requery": True, "prompt_variant": "v1"}
    assert c.tables.consistency_check is True and not hasattr(c.tables, "reask")
    assert c.equations.model_dump() == {"min_validation": 0.6, "retry": True,
                                         "number_anchor": "line_end", "number_rows": True}
    assert c.references.model_dump() == {"llm_split": True, "split_lines_per_call": 120,
                                          "split_view": "image", "split_retry_dpi": 200,
                                          "split_empty_retry": True,
                                          "batch_size": 10, "retry_ungrounded_frac": 0.3}
    assert c.citations.model_dump() == {"llm_resolve": True, "max_resolve_calls": 2,
                                         "max_candidates": 40, "column_tol": 10.0,
                                         "group_mentions": True,
                                         "numeric_gate": "marker",
                                         "numeric_ranges": True,
                                         "numeric_locator": True,
                                         "link_bracket_span": True}  # PKG-137 G (phase A)
    assert c.sections.model_dump() == {"number_label": "printed"}
    assert c.metadata.model_dump() == {"use_image": True, "name_marks": "script",
                                       "truncation_retry": "double"}
    lay = c.layout.model_dump()
    assert lay["gap_k"] == 0.3 and lay["min_gutter"] == 8.0
    assert lay["equation_math_share"] == 0.5 and lay["equation_max_lines"] == 6
    assert lay["c_protect"] == 0.95 and lay["c_eq"] == 0.4
    assert c.stages.skip == []
    assert c.insights.think is False and c.insights.max_input_tokens == 45000
    assert c.strict is False


def test_nested_defaults_not_shared():
    a, b = Config(), Config()
    a.stages.skip.append("insights")
    assert b.stages.skip == []


def test_load_none_and_yaml(tmp_path):
    assert Config.load(None) == Config()
    p = tmp_path / "cfg.yaml"
    p.write_text("use_llm: false\nllm:\n  cache_mode: ro\nstages:\n  skip: [insights]\n",
                 encoding="utf-8")
    c = Config.load(p)
    assert c.use_llm is False and c.llm.cache_mode == "ro" and c.stages.skip == ["insights"]
    assert c.llm.base_url == "http://localhost:9931"
    assert Config.load(str(p)) == c
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    assert Config.load(empty) == Config()


def test_unknown_and_invalid_rejected(tmp_path):
    with pytest.raises(ValidationError):
        Config.model_validate({"bogus": 1})
    with pytest.raises(ValidationError):
        Config.model_validate({"llm": {"bogus": 1}})
    with pytest.raises(ValidationError):
        Config.model_validate({"order_policy": "random"})
    with pytest.raises(ValidationError):
        Config.model_validate({"llm": {"cache_mode": "maybe"}})
    with pytest.raises(ValidationError):
        Config.model_validate({"table_dpi": 200})
    with pytest.raises(ValidationError):
        Config.model_validate({"tables": {"reask": True}})
    with pytest.raises(ValidationError):
        Config.model_validate({"layout": {"bogus": 1}})
    with pytest.raises(ValidationError):
        Config.model_validate({"page_layout": {"output": "both"}})


DPI_FIELDS = [("layout_dpi",), ("equation_dpi",), ("second_pass", "dpi"),
              ("tables", "page_dpi"), ("tables", "verify_page_dpi"), ("tables", "crop_dpi")]


def _nested(path: tuple[str, ...], value: object) -> dict:
    out: object = value
    for name in reversed(path):
        out = {name: out}
    assert isinstance(out, dict)
    return out


@pytest.mark.parametrize("path", DPI_FIELDS)
def test_dpi_range(path):
    for ok in (36, 600):
        Config.model_validate(_nested(path, ok))
    for bad in (35, 601, 10000, 0):
        with pytest.raises(ValidationError):
            Config.model_validate(_nested(path, bad))


def test_hash_format_and_stable_across_processes():
    h = Config().config_hash()
    assert len(h) == 12 and all(ch in "0123456789abcdef" for ch in h)
    out = subprocess.run(
        [sys.executable, "-c", "from paperparse.config import Config;"
                               "print(Config().config_hash())"],
        capture_output=True, text=True, check=True).stdout.strip()
    assert out == h


@pytest.mark.parametrize("update", [
    {"llm": {"base_url": "http://other:1"}},
    {"llm": {"model_tag": "other"}},
    {"llm": {"cache_dir": "x"}},
    {"llm": {"cache_mode": "off"}},
    {"use_llm": False},
    {"layout_dpi": 150},
    {"equation_dpi": 300},
    {"role_policy": "rules"},
    {"order_policy": "hybrid"},
    {"page_layout": {"variant": "prior=none"}},
    {"page_layout": {"output": "split"}},
    {"page_layout": {"protect_conf": 0.8}},
    {"page_layout": {"hybrid_conf": 0.5}},
    {"page_layout": {"max_missing_frac": 0.3}},
    {"page_layout": {"max_blocks_per_call": 60}},
    {"page_layout": {"text_head_chars": 50}},
    {"page_layout": {"text_tail_chars": 30}},
    {"page_layout": {"max_tokens_base": 1000}},
    {"page_layout": {"max_tokens_per_block": 16}},
    {"page_layout": {"runin": False}},
    {"page_layout": {"heading_policy": "protected"}},
    {"page_layout": {"runin_extent": "style"}},
    {"page_layout": {"caption_policy": "protected"}},  # PKG-128 (default adjudicate since PKG-139)
    {"second_pass": {"enabled": False}},
    {"second_pass": {"order_check": False}},
    {"second_pass": {"role_check": False}},
    {"second_pass": {"disagree_conf": 0.7}},
    {"second_pass": {"dpi": 150}},
    {"second_pass": {"crop_margin_frac": 0.2}},
    {"second_pass": {"max_regions_per_page": 3}},
    {"second_pass": {"max_calls_per_paper": 10}},
    {"tables": {"page_dpi": 150}},
    {"tables": {"max_cell_lines": 3}},
    {"tables": {"consistency_check": False}},
    {"tables": {"agree_frac": 0.9}},
    {"tables": {"verify_page_dpi": 300}},
    {"tables": {"crop_margin_frac": 0.1}},
    {"tables": {"crop_dpi": 300}},
    {"tables": {"body_word_frac": 0.5}},
    {"tables": {"truncation_retry": "same"}},
    {"tables": {"output": "grid"}},
    {"tables": {"invalid_requery": False}},
    {"tables": {"prompt_variant": "rows"}},
    {"equations": {"min_validation": 0.5}},
    {"equations": {"retry": False}},
    {"equations": {"number_anchor": "text_end"}},
    {"equations": {"number_rows": False}},
    {"references": {"llm_split": False}},
    {"references": {"split_lines_per_call": 100}},
    {"references": {"split_view": "text"}},
    {"references": {"split_retry_dpi": 150}},
    {"references": {"split_empty_retry": False}},
    {"references": {"batch_size": 5}},
    {"references": {"retry_ungrounded_frac": 0.2}},
    {"citations": {"llm_resolve": False}},
    {"citations": {"max_resolve_calls": 1}},
    {"citations": {"max_candidates": 20}},
    {"citations": {"column_tol": 5.0}},
    {"citations": {"group_mentions": False}},
    {"citations": {"numeric_gate": "document"}},
    {"citations": {"numeric_ranges": False}},
    {"citations": {"numeric_locator": False}},
    {"citations": {"link_bracket_span": False}},  # PKG-137 G (default true since phase A)
    {"sections": {"number_label": "legacy"}},
    {"metadata": {"use_image": False}},
    {"metadata": {"name_marks": "text"}},
    {"metadata": {"truncation_retry": "off"}},
    {"stages": {"skip": ["tables"]}},
    {"insights": {"think": True}},
    {"insights": {"max_input_tokens": 1000}},
    {"inline_math": {"source": "off"}},  # PKG-127: "proposal" is the default
    {"inline_math": {"proposal_dir": "x"}},
    {"inline_math": {"proposal_model": "m"}},
    {"inline_math": {"context_tokens": 3}},
    {"strict": True},
    {"cont_interposed": "keep"},  # PKG-126: "outside" is the default
])
def test_hash_changes_with_every_field(update):
    assert Config.model_validate(update).config_hash() != Config().config_hash()


LAYOUT_FIELDS = sorted(LayoutConfig.model_fields)


@pytest.mark.parametrize("name", LAYOUT_FIELDS)
def test_hash_changes_with_every_layout_field(name):
    value = getattr(LayoutConfig(), name)
    if isinstance(value, bool):          # feature switches (PKG-55)
        new = not value
    elif isinstance(value, str):         # keyed behaviours (PKG-87 column_check)
        new = {"off": "vlm", "vlm": "off"}[value]
    else:
        assert value > 0
        new = value + 1 if isinstance(value, int) else value / 2
    cfg = Config.model_validate({"layout": {name: new}})
    assert cfg.config_hash() != Config().config_hash()


SEGMENT_SWITCHES = ("seg_hanging_indent", "seg_label_merge", "seg_eqnum_attach", "seg_cell_lanes",
                    "zone_absorb_tails", "zone_slab_refine")


def test_segment_feature_switches_and_restored_knobs_pinned():
    # PKG-55: the six feature switches default on (= pre-prune segmenter); the 14 knobs of
    # those features are back with their pre-prune defaults; the histogram stays bounded
    lay = LayoutConfig().model_dump()
    assert {k: lay[k] for k in SEGMENT_SWITCHES} == dict.fromkeys(SEGMENT_SWITCHES, True)
    assert {k: lay[k] for k in (
        "tail_gap", "tail_align", "tail_row_tol", "tail_above", "tail_size_tol", "slab_gap",
        "min_refine_lines", "align_em", "justified_max_clusters", "justified_max_gap_em",
        "justified_left_em", "justified_right_em", "label_max_chars", "label_text_chars")} == {
        "tail_gap": 0.6, "tail_align": 1.0, "tail_row_tol": 0.3, "tail_above": 0.5,
        "tail_size_tol": 0.4, "slab_gap": 1.0, "min_refine_lines": 8, "align_em": 0.5,
        "justified_max_clusters": 3, "justified_max_gap_em": 4.0, "justified_left_em": 2.5,
        "justified_right_em": 1.5, "label_max_chars": 8, "label_text_chars": 15}
    assert lay["max_histogram_bins"] == 8192
    for k in SEGMENT_SWITCHES:          # plain config: part of the dump and the hash
        assert Config.model_validate({"layout": {k: False}}).config_hash() != Config().config_hash()


def test_layout_prior_confidences_are_capped():
    # DESIGN §20 P7: non-deterministic rule confidences are <= 0.6
    with pytest.raises(ValidationError):
        Config.model_validate({"layout": {"c_title": 0.85}})


def test_hash_covers_every_field():
    # Guard: a field added later must be added to the parametrized list above.
    def leaves(model, prefix=""):
        out = []
        for name, value in model:
            if isinstance(value, BaseModel):
                out += leaves(value, prefix + name + ".")
            else:
                out.append(prefix + name)
        return out
    # 67 = 61 hashed leaves + llm.max_concurrency and the five backend keys; PKG-102 adds
    # llm.cache_prompt (transport, not hashed)
    # (provider, model, api_key_env, context_size, budget_usd; deliberately not hashed)
    # PKG-67 adds page_layout.runin_extent (hashed)
    # PKG-101 adds metadata.name_marks and metadata.truncation_retry (hashed)
    # PKG-106 adds references.split_empty_retry (hashed)
    # PKG-87 adds layout.column_check (hashed; counted in LAYOUT_FIELDS)
    # PKG-116 adds inline_math.source / proposal_dir / proposal_model / context_tokens (hashed)
    # PKG-123 adds cont_interposed (hashed)
    # PKG-128 adds page_layout.caption_policy (hashed)
    # PKG-137 adds citations.link_bracket_span (hashed)
    assert len(leaves(Config())) == 83 + len(LAYOUT_FIELDS)


# PKG-43: the default hash captured before llm.max_concurrency was added
DEFAULT_HASH_PRE_PKG43 = "b74c066bfb14"


# PKG-58: the default hash with page_layout.runin (accepted: true) / heading_policy added
DEFAULT_HASH_PKG58 = "c19cd3b126f3"
# PKG-60: the default hash with equations.number_anchor (accepted: "line_end") added
DEFAULT_HASH_PKG60 = "016536ce7c73"
# PKG-69: the default hash with tables.truncation_retry (accepted: "double") added
DEFAULT_HASH_PKG69 = "d98925b2b571"
# PKG-66: the default hash with equations.number_rows (accepted: true) added
DEFAULT_HASH_PKG66 = "7f5826ee0162"
# PKG-70: the default hash with tables.output (default "cells") added
DEFAULT_HASH_PKG70 = "135dbf3774f1"
# PKG-48: the default hash with tables.invalid_requery (default false) added
DEFAULT_HASH_PKG48 = "02c56557180b"
# PKG-52: the default hash with references.split_view / split_retry_dpi (default "text") added
DEFAULT_HASH_PKG52 = "a9cf68e97f9a"
# PKG-49: the default hash with tables.prompt_variant (default "v1") added
DEFAULT_HASH_PKG49 = "b2ca8780a56b"
# PKG-86: the default hash with references.split_view flipped to "image" (PKG-52 accepted)
DEFAULT_HASH_PKG86 = "2a584ff2b189"
# PKG-82: the default hash with citations.numeric_ranges / numeric_locator added (both false)
DEFAULT_HASH_PKG82_KEYS = "4c1587ae15a0"
# PKG-82 R accepted: citations.numeric_ranges flipped to true
DEFAULT_HASH_PKG82_R = "fb29bd592ec8"
# PKG-82 L accepted: citations.numeric_locator flipped to true
DEFAULT_HASH_PKG82 = "ae20d8b651b2"
# PKG-93: the default hash with sections.number_label (default "legacy") added
DEFAULT_HASH_PKG93_KEYS = "ade155e5fcb9"
# PKG-93 accepted: sections.number_label flipped to "printed"
DEFAULT_HASH_PKG93 = "a3bd3dac290f"
# PKG-67: the default hash with page_layout.runin_extent (default "style") added
DEFAULT_HASH_PKG67_KEYS = "060fea87d3c5"
# PKG-105 accepted: tables.invalid_requery flipped to true (item 19 (c))
DEFAULT_HASH_PKG105 = "611af9b3c58f"
# PKG-67 accepted (amendment 8d): page_layout.runin_extent flipped to "vlm"
DEFAULT_HASH_PKG67 = "8951ac84b559"
# PKG-101: the default hash with metadata.name_marks ("text") / truncation_retry ("off") added
DEFAULT_HASH_PKG101_KEYS = "0ce0842cfcf2"
# PKG-101 M accepted: metadata.name_marks flipped to "script"
DEFAULT_HASH_PKG101_M = "e5ad17b184f6"
# PKG-106: the default hash with references.split_empty_retry (default false) added
DEFAULT_HASH_PKG106_KEYS = "8a31b9e74a9d"
# PKG-106 accepted (item 19 (c)): references.split_empty_retry flipped to true
DEFAULT_HASH_PKG106 = "2407e5f87a09"
# PKG-101 R accepted (item 19 (c)): metadata.truncation_retry flipped to "double"
DEFAULT_HASH_PKG101_R = "9165c59f15a5"
# PKG-87: the default hash with layout.column_check (default "off") added
DEFAULT_HASH_PKG87_KEYS = "7b333e491fe8"
# PKG-116: the default hash with the inline_math section (default source "off") added
DEFAULT_HASH_PKG116_KEYS = "1dd7bac50964"
# PKG-123: the default hash with cont_interposed (default "keep") added
DEFAULT_HASH_PKG123_KEYS = "897c2b9e5eae"
# PKG-126 accepted (PKG-87 + PKG-123, one change): layout.column_check flipped to "vlm" and
# cont_interposed flipped to "outside"
DEFAULT_HASH_PKG126 = "29bbcc6ec4bf"
# PKG-127 accepted (PKG-116 restated on 29bbcc6ec4bf): inline_math.source flipped to
# "proposal" with inline_math.proposal_model "chandra-2"
DEFAULT_HASH_PKG127 = "5f9090104a7c"
# the two inline_math values before the PKG-127 flip
PRE_PKG127 = {"inline_math": {"source": "off", "proposal_model": None}}
# the values before the PKG-126 flip (bench/configs/m3-defaults.yaml), with the inline_math
# values before the PKG-127 flip
PRE_PKG126 = {"layout": {"column_check": "off"}, "cont_interposed": "keep", **PRE_PKG127}
INLINE_ON_M = {"inline_math": {"source": "proposal", "proposal_model": "m"}}
# PKG-128: the default hash with page_layout.caption_policy (default "protected") added
DEFAULT_HASH_PKG128_KEYS = "e708c3b2f00d"
# PKG-139 phase V: page_layout.caption_policy flipped to "adjudicate" (PKG-128 accepted on the
# restated runs); = the hash of bench/configs/q128-caption-adjudicate.yaml on the dump without
# citations.link_bracket_span (pre137_hash; with the key that file hashes to today's default)
DEFAULT_HASH_PKG139 = "07a1b3a368ae"
PRE_PKG139 = {"page_layout": {"caption_policy": "protected"}}
# PKG-137: the default hash with citations.link_bracket_span added (false)
DEFAULT_HASH_PKG137_KEYS = "92fad4bc36d9"
# PKG-137 G phase A: citations.link_bracket_span flipped to true (accepted, item 19 (a)); = the
# hash of bench/configs/q137-bracket.yaml
DEFAULT_HASH_PKG137 = "652021c1fca2"
PRE_PKG137G = {"citations": {"link_bracket_span": False}}
PKG137_KEYS = ("link_bracket_span",)


def _pop_pkg137(d: dict) -> None:
    """Remove the PKG-137 key from a dump: every pin before PKG-137 was taken without it."""
    for k in PKG137_KEYS:
        d["citations"].pop(k)


def pre137_hash(cfg: Config) -> str:
    """config_hash of the dump before PKG-137 (citations.link_bracket_span removed): the
    PKG-128 / PKG-139 pins were taken on that dump."""
    import hashlib
    import json
    d = cfg.model_dump(mode="json")
    for k in ("max_concurrency", "cache_prompt", "provider", "model", "api_key_env",
              "context_size", "budget_usd"):
        d["llm"].pop(k)
    _pop_pkg137(d)
    payload = json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def pre128_hash(cfg: Config) -> str:
    """config_hash of the dump before PKG-128 (page_layout.caption_policy removed): the
    pins below were taken on that dump."""
    import hashlib
    import json
    d = cfg.model_dump(mode="json")
    for k in ("max_concurrency", "cache_prompt", "provider", "model", "api_key_env",
              "context_size", "budget_usd"):
        d["llm"].pop(k)
    d["page_layout"].pop("caption_policy")
    _pop_pkg137(d)
    payload = json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def test_default_hash_unchanged_by_max_concurrency():
    import hashlib
    import json
    assert Config().config_hash() == DEFAULT_HASH_PKG137
    # PKG-137 G phase A: the previous default is the key at false
    assert Config(**PRE_PKG137G).config_hash() == DEFAULT_HASH_PKG137_KEYS
    assert pre137_hash(Config()) == DEFAULT_HASH_PKG139  # PKG-137: the PKG-139 pin
    # PKG-139 phase V: the previous default is the key at "protected"
    assert pre137_hash(Config(**PRE_PKG139)) == DEFAULT_HASH_PKG128_KEYS  # PKG-137: restated
    # PKG-128: every older pin is restated on the dump without page_layout.caption_policy
    assert pre128_hash(Config()) == DEFAULT_HASH_PKG127
    # the previous default, restated with the two inline_math values before the PKG-127 flip
    assert pre128_hash(Config(**PRE_PKG127)) == DEFAULT_HASH_PKG126
    assert pre128_hash(Config(cont_interposed="keep", **PRE_PKG127)) != DEFAULT_HASH_PKG126
    assert pre128_hash(Config(layout={"column_check": "off"}, **PRE_PKG127)) \
        != DEFAULT_HASH_PKG126
    # the default before PKG-126, restated with the values before the PKG-126 flip
    assert pre128_hash(Config(**PRE_PKG126)) == DEFAULT_HASH_PKG123_KEYS
    assert pre128_hash(Config(**{**PRE_PKG126, **INLINE_ON_M})) != DEFAULT_HASH_PKG123_KEYS

    def without_cont_interposed(cfg: Config) -> str:  # the dump before PKG-123
        d = cfg.model_dump(mode="json")
        d["page_layout"].pop("caption_policy")  # PKG-128
        _pop_pkg137(d)
        for k in ("max_concurrency", "cache_prompt", "provider", "model", "api_key_env",
                  "context_size", "budget_usd"):
            d["llm"].pop(k)
        d.pop("cont_interposed")
        payload = json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    assert without_cont_interposed(Config(**PRE_PKG126)) == DEFAULT_HASH_PKG116_KEYS
    assert without_cont_interposed(Config(**{**PRE_PKG126, **INLINE_ON_M})) \
        != DEFAULT_HASH_PKG116_KEYS

    def without_inline_math(cfg: Config) -> str:  # the dump before PKG-116
        d = cfg.model_dump(mode="json")
        d["page_layout"].pop("caption_policy")  # PKG-128
        _pop_pkg137(d)
        for k in ("max_concurrency", "cache_prompt", "provider", "model", "api_key_env",
                  "context_size", "budget_usd"):
            d["llm"].pop(k)
        d.pop("inline_math")
        d.pop("cont_interposed")
        payload = json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    assert without_inline_math(Config(**PRE_PKG126)) == DEFAULT_HASH_PKG87_KEYS
    assert without_inline_math(Config(layout={"column_check": "vlm"})) != DEFAULT_HASH_PKG87_KEYS

    def without_column_check(cfg: Config) -> str:  # the dump before PKG-87
        d = cfg.model_dump(mode="json")
        d["page_layout"].pop("caption_policy")  # PKG-128
        _pop_pkg137(d)
        for k in ("max_concurrency", "cache_prompt", "provider", "model", "api_key_env",
                  "context_size", "budget_usd"):
            d["llm"].pop(k)
        d["layout"].pop("column_check")
        d.pop("inline_math")
        d.pop("cont_interposed")
        payload = json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    assert without_column_check(Config()) == DEFAULT_HASH_PKG101_R
    off_r = {"truncation_retry": "off"}  # the default before the PKG-101 R flip
    assert without_column_check(Config(metadata=off_r)) == DEFAULT_HASH_PKG106
    assert without_column_check(Config(metadata=off_r, references={"split_empty_retry": False})
                                ) == DEFAULT_HASH_PKG106_KEYS

    def without_split_empty(cfg: Config) -> str:  # the dump before PKG-106
        d = cfg.model_dump(mode="json")
        d["page_layout"].pop("caption_policy")  # PKG-128
        _pop_pkg137(d)
        for k in ("max_concurrency", "cache_prompt", "provider", "model", "api_key_env",
                  "context_size", "budget_usd"):
            d["llm"].pop(k)
        d["references"].pop("split_empty_retry")
        d["layout"].pop("column_check")
        d.pop("inline_math")
        d.pop("cont_interposed")
        payload = json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    # the previous defaults, restated on the dump without the PKG-106 key
    assert without_split_empty(Config(metadata=off_r)) == DEFAULT_HASH_PKG101_M
    assert without_split_empty(Config(metadata={**off_r, "name_marks": "text"})) == \
        DEFAULT_HASH_PKG101_KEYS

    def without_metadata_keys(cfg: Config) -> str:  # the dump before PKG-101
        d = cfg.model_dump(mode="json")
        d["page_layout"].pop("caption_policy")  # PKG-128
        _pop_pkg137(d)
        for k in ("max_concurrency", "cache_prompt", "provider", "model", "api_key_env",
                  "context_size", "budget_usd"):
            d["llm"].pop(k)
        for k in ("name_marks", "truncation_retry"):
            d["metadata"].pop(k)
        d["references"].pop("split_empty_retry")
        d["layout"].pop("column_check")
        d.pop("inline_math")
        d.pop("cont_interposed")
        payload = json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    assert without_metadata_keys(Config()) == DEFAULT_HASH_PKG67
    # the previous defaults, restated on the dump with the old values (PKG-67 / PKG-105 flips)
    assert without_metadata_keys(Config(page_layout={"runin_extent": "style"})) == \
        DEFAULT_HASH_PKG105
    assert without_metadata_keys(Config(page_layout={"runin_extent": "style"},
                                        tables={"invalid_requery": False})) == \
        DEFAULT_HASH_PKG67_KEYS

    def pre105(**kw) -> Config:  # the default before PKG-105 / PKG-67 flipped their keys
        pl = {"runin_extent": "style", **kw.pop("page_layout", {})}
        return Config(tables={"invalid_requery": False}, page_layout=pl, **kw)

    def without_runin_extent(cfg: Config) -> str:  # the dump before PKG-67
        d = cfg.model_dump(mode="json")
        d["page_layout"].pop("caption_policy")  # PKG-128
        _pop_pkg137(d)
        for k in ("max_concurrency", "cache_prompt", "provider", "model", "api_key_env",
                  "context_size", "budget_usd"):
            d["llm"].pop(k)
        d["page_layout"].pop("runin_extent")
        for k in ("name_marks", "truncation_retry"):
            d["metadata"].pop(k)
        d["references"].pop("split_empty_retry")
        d["layout"].pop("column_check")
        d.pop("inline_math")
        d.pop("cont_interposed")
        payload = json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    assert without_runin_extent(pre105()) == DEFAULT_HASH_PKG93
    assert without_runin_extent(pre105(sections={"number_label": "legacy"})) == \
        DEFAULT_HASH_PKG93_KEYS

    def without_sections(cfg: Config) -> str:  # the dump before PKG-93 added `sections`
        d = cfg.model_dump(mode="json")
        d["page_layout"].pop("caption_policy")  # PKG-128
        _pop_pkg137(d)
        for k in ("max_concurrency", "cache_prompt", "provider", "model", "api_key_env",
                  "context_size", "budget_usd"):
            d["llm"].pop(k)
        d["page_layout"].pop("runin_extent")
        d.pop("sections")
        for k in ("name_marks", "truncation_retry"):
            d["metadata"].pop(k)
        d["references"].pop("split_empty_retry")
        d["layout"].pop("column_check")
        d.pop("inline_math")
        d.pop("cont_interposed")
        payload = json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    assert without_sections(pre105()) == DEFAULT_HASH_PKG82
    assert without_sections(pre105(citations={"numeric_locator": False})) == DEFAULT_HASH_PKG82_R
    assert without_sections(pre105(citations={"numeric_ranges": False, "numeric_locator": False}
                                   )) == DEFAULT_HASH_PKG82_KEYS
    # without the PKG-82 keys the default is the PKG-86 one; with split_view back at
    # "text" the PKG-49 one; without the PKG-58 / PKG-60 / PKG-69 / PKG-66 / PKG-70 /
    # PKG-48 / PKG-52 / PKG-49 keys the dump hashes to the pre-PKG-43 default
    dump = pre105().model_dump(mode="json")
    for k in ("max_concurrency", "cache_prompt", "provider", "model", "api_key_env",
              "context_size", "budget_usd"):
        dump["llm"].pop(k)
    dump["page_layout"].pop("caption_policy")  # PKG-128
    _pop_pkg137(dump)
    dump["page_layout"].pop("runin_extent")
    dump.pop("sections")
    for k in ("name_marks", "truncation_retry"):
        dump["metadata"].pop(k)
    dump["references"].pop("split_empty_retry")
    dump["layout"].pop("column_check")
    dump.pop("inline_math")
    dump.pop("cont_interposed")
    for k in ("numeric_ranges", "numeric_locator"):
        dump["citations"].pop(k)
    payload = json.dumps(dump, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(payload.encode()).hexdigest()[:12] == DEFAULT_HASH_PKG86
    dump["references"]["split_view"] = "text"
    payload = json.dumps(dump, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(payload.encode()).hexdigest()[:12] == DEFAULT_HASH_PKG49
    dump["tables"].pop("prompt_variant")
    payload = json.dumps(dump, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(payload.encode()).hexdigest()[:12] == DEFAULT_HASH_PKG52
    for k in ("split_view", "split_retry_dpi"):
        dump["references"].pop(k)
    payload = json.dumps(dump, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(payload.encode()).hexdigest()[:12] == DEFAULT_HASH_PKG48
    dump["tables"].pop("invalid_requery")
    payload = json.dumps(dump, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(payload.encode()).hexdigest()[:12] == DEFAULT_HASH_PKG70
    dump["tables"].pop("output")
    payload = json.dumps(dump, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(payload.encode()).hexdigest()[:12] == DEFAULT_HASH_PKG66
    dump["equations"].pop("number_rows")
    payload = json.dumps(dump, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(payload.encode()).hexdigest()[:12] == DEFAULT_HASH_PKG69
    dump["tables"].pop("truncation_retry")
    payload = json.dumps(dump, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(payload.encode()).hexdigest()[:12] == DEFAULT_HASH_PKG60
    dump["equations"].pop("number_anchor")
    payload = json.dumps(dump, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(payload.encode()).hexdigest()[:12] == DEFAULT_HASH_PKG58
    for k in ("runin", "heading_policy"):
        dump["page_layout"].pop(k)
    payload = json.dumps(dump, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(payload.encode()).hexdigest()[:12] == DEFAULT_HASH_PRE_PKG43


@pytest.mark.parametrize("n", [2, 8, 256])
def test_max_concurrency_is_excluded_from_hash(n):
    c = Config.model_validate({"llm": {"max_concurrency": n}})
    assert c.llm.max_concurrency == n
    assert c.config_hash() == Config().config_hash()
    assert c.model_dump()["llm"]["max_concurrency"] == n  # still in the dump / run meta


@pytest.mark.parametrize("bad", [0, -1, 257])
def test_max_concurrency_range(bad):
    with pytest.raises(ValidationError):
        Config.model_validate({"llm": {"max_concurrency": bad}})


# ---------------------------------------------------------------- PKG-102 cache_prompt
def test_cache_prompt_default_and_hash_unchanged():
    assert Config().llm.cache_prompt is True
    off = Config.model_validate({"llm": {"cache_prompt": False}})
    assert off.llm.cache_prompt is False
    assert off.config_hash() == Config().config_hash() == DEFAULT_HASH_PKG137
    assert off.model_dump()["llm"]["cache_prompt"] is False  # still in the dump / run meta


# ---------------------------------------------------------------- PKG-123 cont_interposed
def test_cont_interposed_key():
    assert Config().cont_interposed == "outside"  # default since PKG-126
    assert Config.model_validate({"cont_interposed": "outside"}).cont_interposed == "outside"
    for bad in ("after", "before"):  # amendment a: the value `before` was renamed `outside`
        with pytest.raises(ValidationError):
            Config.model_validate({"cont_interposed": bad})
        with pytest.raises(ValidationError):
            Config(cont_interposed=bad)
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "bench" / "configs"
    import yaml

    def on_pre126(name: str) -> Config:  # the candidate config on the pre-PKG-126 defaults
        data = yaml.safe_load((root / name).read_text(encoding="utf-8"))
        return Config.model_validate({**PRE_PKG126, **data,
                                      "layout": {**PRE_PKG126["layout"], **data.get("layout", {})}})
    alone, both = on_pre126("q123-contig.yaml"), on_pre126("q123-contig-87.yaml")
    assert alone.cont_interposed == both.cont_interposed == "outside"
    assert alone.layout.column_check == "off" and both.layout.column_check == "vlm"
    assert alone.model_dump(exclude={"cont_interposed"}) == \
        Config(**PRE_PKG126).model_dump(exclude={"cont_interposed"})
    # PKG-126: the accepted candidate is the default (restated with the inline_math values
    # before the PKG-127 flip)
    data = yaml.safe_load((root / "q123-contig-87.yaml").read_text(encoding="utf-8"))
    assert "inline_math" not in data
    assert pre128_hash(Config.model_validate({**data, **PRE_PKG127})) == DEFAULT_HASH_PKG126


# ---------------------------------------------------------------- PKG-126 default flip
def test_pkg126_defaults_and_milestone_configs():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "bench" / "configs"
    assert Config().layout.column_check == "vlm" and Config().cont_interposed == "outside"
    assert pre128_hash(Config(**PRE_PKG127)) == DEFAULT_HASH_PKG126  # PKG-127: old inline values
    m3 = Config.load(root / "m3-defaults.yaml")
    assert m3.layout.column_check == "off" and m3.cont_interposed == "keep"
    assert pre128_hash(m3) == DEFAULT_HASH_PKG123_KEYS
    assert m3.model_dump() == Config(**PRE_PKG126, **PRE_PKG139,
                                     **PRE_PKG137G).model_dump()  # PKG-139 V, PKG-137 G A
    # the milestone-1 restatement keeps its hash across the flip (the two old values added)
    m1 = Config.load(root / "m1-defaults.yaml")
    assert m1.layout.column_check == "off" and m1.cont_interposed == "keep"
    assert pre128_hash(m1) == "57dfcb39ecdf"


# ---------------------------------------------------------------- PKG-127 default flip
def test_pkg127_defaults_and_milestone_configs():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "bench" / "configs"
    im = Config().inline_math
    assert (im.source, im.proposal_model, im.proposal_dir) == \
        ("proposal", "chandra-2", "cache/proposals")
    assert pre128_hash(Config()) == DEFAULT_HASH_PKG127
    # the two old inline_math values restate the PKG-126 default; `source: off` alone keeps
    # the model name in the dump and so gives another hash
    assert pre128_hash(Config(**PRE_PKG127)) == DEFAULT_HASH_PKG126
    assert pre128_hash(Config(inline_math={"source": "off"})) not in (
        DEFAULT_HASH_PKG126, DEFAULT_HASH_PKG127)
    # the accepted candidate (bench/configs/q116-inline-math.yaml) is the default
    assert pre128_hash(Config.load(root / "q116-inline-math.yaml")) == DEFAULT_HASH_PKG127
    # milestone restatements keep their hashes across the flip (inline_math switched off)
    for name, h in (("m3-defaults.yaml", DEFAULT_HASH_PKG123_KEYS),
                    ("m1-defaults.yaml", "57dfcb39ecdf")):
        m = Config.load(root / name)
        assert (m.inline_math.source, m.inline_math.proposal_model) == ("off", None), name
        assert pre128_hash(m) == h, name


# ---------------------------------------------------------------- PKG-128 caption_policy
def test_pkg128_caption_policy_key_and_configs():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "bench" / "configs"
    # default "adjudicate" since PKG-139 phase V; "protected" gives the previous default
    assert Config().page_layout.caption_policy == "adjudicate"
    assert pre137_hash(Config()) == DEFAULT_HASH_PKG139  # PKG-137: restated
    assert pre137_hash(Config(**PRE_PKG139)) == DEFAULT_HASH_PKG128_KEYS  # PKG-137: restated
    # the key at "protected" restates the PKG-127 default on the old dump
    assert pre128_hash(Config(**PRE_PKG139)) == DEFAULT_HASH_PKG127
    with pytest.raises(ValidationError):
        Config(page_layout={"caption_policy": "vlm"})
    cand = Config.load(root / "q128-caption-adjudicate.yaml")
    assert cand.page_layout.caption_policy == "adjudicate"
    assert cand.model_dump(exclude={"page_layout": {"caption_policy"}}) == \
        Config().model_dump(exclude={"page_layout": {"caption_policy"}})
    assert pre137_hash(cand) == "07a1b3a368ae" == DEFAULT_HASH_PKG139 != \
        DEFAULT_HASH_PKG128_KEYS  # PKG-137: restated
    # milestone restatements: the pre-PKG-139 behaviour (protected); hashes with the key, on
    # the dump without citations.link_bracket_span
    for name, old, new in (("m3-defaults.yaml", DEFAULT_HASH_PKG123_KEYS, "2ea584263b15"),
                           ("m1-defaults.yaml", "57dfcb39ecdf", "94fcd208ce81")):
        m = Config.load(root / name)
        assert m.page_layout.caption_policy == "protected", name
        assert pre128_hash(m) == old and pre137_hash(m) == new, name  # PKG-137: restated


# ---------------------------------------------------------------- PKG-137 link_bracket_span
def test_pkg137_link_bracket_span_key_and_configs():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "bench" / "configs"
    # default true since PKG-137 G phase A; false gives the previous default
    assert Config().citations.link_bracket_span is True
    assert Config().config_hash() == DEFAULT_HASH_PKG137
    assert Config(**PRE_PKG137G).config_hash() == DEFAULT_HASH_PKG137_KEYS
    # the key at false restates the PKG-139 default on the old dump
    assert pre137_hash(Config(**PRE_PKG137G)) == DEFAULT_HASH_PKG139
    cand = Config.load(root / "q137-bracket.yaml")
    assert cand.citations.link_bracket_span is True
    assert cand.model_dump(exclude={"citations": {"link_bracket_span"}}) == \
        Config().model_dump(exclude={"citations": {"link_bracket_span"}})
    assert cand.config_hash() == "652021c1fca2" == DEFAULT_HASH_PKG137 != DEFAULT_HASH_PKG137_KEYS
    # milestone restatements: the key off; full-dump hashes with the key
    for name, old, new in (("m3-defaults.yaml", "2ea584263b15", "77fd37fc687d"),
                           ("m1-defaults.yaml", "94fcd208ce81", "ea895c76feb2")):
        m = Config.load(root / name)
        assert m.citations.link_bracket_span is False, name
        assert pre137_hash(m) == old and m.config_hash() == new, name
