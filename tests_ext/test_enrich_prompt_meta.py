"""PKG-177: ``enrich.prompt_meta`` — the bounded meta input, the schema, ``to_record``. No model."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
from enrich_helpers import PID_A, make_enrich_doc
from llm_helpers import good_meta

from paperparse_ext.enrich import prompt_meta as pm
from paperparse_ext.enrich.schema import META_LISTS, validate

GOLDEN = Path(__file__).parent / "snapshots" / "enrich_meta_input.txt"


def _doc_with_conclusion() -> dict:
    d = make_enrich_doc()
    blocks = d["blocks"]
    at = next(i for i, b in enumerate(blocks) if b["id"] == "p003-b000")  # before References
    extra = [{"id": "p002-b090", "page": 2, "bbox": [0, 0, 1, 1], "label": "heading", "role": "heading", "order": 0,
              "text": "6 Conclusion", "md": "6 Conclusion", "html": "", "flags": []},
             {"id": "p002-b091", "page": 2, "bbox": [0, 0, 1, 1], "label": "paragraph", "role": "paragraph",
              "order": 0, "text": "We CONCLUDEWORD that widgets work.", "md": "We CONCLUDEWORD that widgets work.",
              "html": "", "flags": []}]
    blocks[at:at] = extra
    n = 0
    for b in blocks:
        if b["order"] is not None:
            b["order"] = n
            n += 1
    return d


def _ids(doc) -> set:
    return {f"b:{b['id']}" for b in doc["blocks"]}


def test_every_line_has_a_valid_id_and_the_fixed_parts_are_present():
    doc = make_enrich_doc()
    text = pm.render_meta_input(doc)
    lines = text.split("\n")
    ids = pm.input_ids(text)
    assert len(ids) == len(lines) and set(ids) <= _ids(doc)
    assert lines[0] == "[b:p000-b001] # Synthetic Paper on Widgets"
    assert lines[1] == "[b:p000-b003] We study ABSTRACTWORD widgets. They are small."
    for cap in ("p001-b007", "p001-b010", "p001-b011"):  # table and figure captions
        assert f"b:{cap}" in ids
    assert "[b:p000-b004] ## 1 Introduction" in lines
    # equations, tables, figures, references, footnotes, furniture and merged blocks are left out
    for gone in ("p001-b004", "p001-b008", "p001-b009", "p003-b001", "p003-b000", "p003-b002", "p000-b000",
                 "p000-b006", "p000-b002", "p001-b012"):
        assert f"b:{gone}" not in ids, gone
    assert len(text) <= pm.DEFAULT_MAX_CHARS


def test_section_lead_budget_and_first_block_cut_at_a_sentence_end():
    text = pm.render_meta_input(make_enrich_doc())
    long_line = next(ln for ln in text.split("\n") if ln.startswith("[b:p002-b001] "))
    body = long_line[len("[b:p002-b001] "):]
    assert len(body) <= pm.LEAD_CHARS and body.endswith(".")
    short = [ln for ln in text.split("\n") if ln.startswith("[b:p002-b0") and not ln.startswith("[b:p002-b00")]
    assert 0 < len(short) < 30  # "5 Short": whole blocks until 1 200 characters, not all 30


def test_conclusion_comes_last_in_full():
    doc = _doc_with_conclusion()
    lines = pm.render_meta_input(doc).split("\n")
    assert lines[-2:] == ["[b:p002-b090] ## 6 Conclusion", "[b:p002-b091] We CONCLUDEWORD that widgets work."]
    assert sum(ln.startswith("[b:p002-b090]") for ln in lines) == 1  # not repeated as a section lead


@pytest.mark.parametrize("max_chars", [400, 700, 1500, 3000])
def test_cut_drops_section_leads_from_the_end_never_title_abstract_captions(max_chars):
    doc = _doc_with_conclusion()
    full = pm.render_meta_input(doc).split("\n")
    text = pm.render_meta_input(doc, max_chars)
    assert len(text) <= max_chars
    ids = pm.input_ids(text)
    assert set(ids) <= _ids(doc)
    for must in ("b:p000-b001", "b:p000-b003", "b:p001-b007", "b:p001-b010", "b:p001-b011"):
        assert must in ids, (max_chars, must)
    fixed = {"b:p000-b001", "b:p000-b003", "b:p001-b007", "b:p001-b010", "b:p001-b011", "b:p002-b090", "b:p002-b091"}
    full_leads = [ln for ln in full if pm.input_ids(ln)[0] not in fixed]
    got_leads = [ln for ln in text.split("\n") if pm.input_ids(ln)[0] not in fixed]
    assert got_leads == full_leads[:len(got_leads)]  # whole sections dropped from the end
    if max_chars <= 400:
        assert not got_leads


def test_tiny_budget_still_bounded():
    text = pm.render_meta_input(make_enrich_doc(), 30)
    assert len(text) <= 30 and text.startswith("[b:p000-b001]")


def test_deterministic_and_golden():
    doc = make_enrich_doc()
    a = pm.render_meta_input(doc)
    assert a == pm.render_meta_input(copy.deepcopy(doc)) and doc == make_enrich_doc()  # pure
    assert a == GOLDEN.read_text(encoding="utf-8")


def test_schema_limits_and_prompt_hash_covers_the_rules():
    s = pm.SCHEMA_JSON
    assert s["properties"]["keywords"]["maxItems"] == 15
    for k in META_LISTS:
        assert s["properties"]["meta"]["properties"][k]["maxItems"] == 8
    assert s["additionalProperties"] is False and set(s["required"]) == {"summary", "keywords", "meta"}
    assert len(pm.PROMPT_SHA256) == 64
    p = pm.profile("Qwen/Qwen3.8-27B")
    assert p == {"prompt": "meta/v1", "prompt_sha256": pm.PROMPT_SHA256, "model": "Qwen/Qwen3.8-27B",
                 "params": {"temperature": 0.0, "sampling": "greedy", "seed": 20261127, "max_chars": 24000,
                            "max_tokens": 4096}}
    card = pm.profile("m", sampling="card")["params"]
    assert card["sampling"] == "card" and card["temperature"] == 0.7
    with pytest.raises(ValueError):
        pm.profile("m", sampling="hot")


def _strings(node, path="$"):
    if node.get("type") == "string":
        yield path, node
    for k, v in (node.get("properties") or {}).items():
        yield from _strings(v, f"{path}.{k}")
    if isinstance(node.get("items"), dict):
        yield from _strings(node["items"], f"{path}[]")
    for i, v in enumerate(node.get("anyOf") or []):
        yield from _strings(v, f"{path}|{i}")


def test_every_schema_string_has_a_max_length():
    found = dict(_strings(pm.SCHEMA_JSON))
    unbounded = [p for p, n in found.items() if "maxLength" not in n and "enum" not in n]  # an enum is bounded
    assert found and not unbounded, unbounded
    assert found["$.keywords[].term"]["maxLength"] == 80 and found["$.meta.tasks[].name"]["maxLength"] == 120
    assert found["$.meta.tasks[].evidence[].quote"]["maxLength"] == 300
    assert found["$.summary.tldr.text"]["maxLength"] == 400


def test_prompt_hash_is_pinned_with_its_format():
    """Any change of the prompt, retry note, schema, request shape or sampling changes the hash: bump
    META_INPUT_FORMAT and this pair together (stored records are then asked again)."""
    assert (pm.META_INPUT_FORMAT, pm.PROMPT_SHA256) == (
        2, "a8f49c25d65436864970b60a0858150dd079cac15e6649739a3cb4569484584f")
    assert "rejected" in pm.RETRY_NOTE and pm.REQUEST_SHAPE["cut_retry"] == pm.CUT_RETRY


def test_string_errors_and_base_profile():
    assert pm.string_errors({"a": ["ok", "W\ud83dA"]}) == ["$.a[1]: not encodable text (lone surrogate)"]
    assert pm.string_errors({"a": "fine ü"}) == []
    p = pm.profile("m")
    rec = pm.to_record(PID_A, {}, p, None, {"backend": "vllm", "ground_format": 1})
    assert rec["profile"]["params"]["run"] == {"backend": "vllm", "ground_format": 1}
    assert pm.base_profile(rec["profile"]) == p and "run" not in p["params"]


def test_to_record_valid_for_a_well_formed_answer():
    text = pm.render_meta_input(make_enrich_doc())
    rec = pm.to_record(PID_A, good_meta(pm.USER_TEMPLATE.format(paper=text)), pm.profile("m"),
                       {"tokens_in": 10, "tokens_out": 5})
    assert validate(rec) == []
    assert rec["facts"] == [] and rec["usage"] == {"tokens_in": 10, "tokens_out": 5, "cost_usd": 0}
    assert "created" not in rec  # no wall-clock value in a record


def test_to_record_does_not_repair_an_answer():
    ans = good_meta(pm.USER_TEMPLATE.format(paper=pm.render_meta_input(make_enrich_doc())))
    bad = dict(ans, extra_field=1)
    assert any("extra_field: unknown key" in e for e in validate(pm.to_record(PID_A, bad, pm.profile("m"), None)))
    nokw = {k: v for k, v in ans.items() if k != "keywords"}
    assert "keywords: required list" in validate(pm.to_record(PID_A, nokw, pm.profile("m"), None))
    sneaky = dict(ans, profile={"prompt": "x", "model": "y"}, facts=[{"metric": "F1"}])
    rec = pm.to_record(PID_A, sneaky, pm.profile("m"), None)
    assert rec["profile"]["prompt"] == "meta/v1" and rec["facts"] == []  # the model cannot set them
    assert any("_model_profile: unknown key" in e for e in validate(rec))
    assert validate(pm.to_record(PID_A, ["not", "an", "object"], pm.profile("m"), None))


def test_retry_messages_carry_the_errors():
    msgs = pm.messages("[b:x] y")
    more = pm.retry_messages(msgs, "{bad", [f"e{i}" for i in range(25)])
    assert more[:2] == msgs and more[2] == {"role": "assistant", "content": "{bad"}
    assert "- e0" in more[3]["content"] and "- e19" in more[3]["content"] and "5 more" in more[3]["content"]
