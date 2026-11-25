"""Opus escalation: dry run, mock transport, caps, cache, ledger, HTTP 402. No network."""

from __future__ import annotations

import json

import pytest
from chandra_helpers import make_pdf

from paperparse_ext.chandra.assemble import Block
from paperparse_ext.chandra.escalate import Escalator
from paperparse_ext.chandra.textcheck import Check


def _block(i: int, flags=("low_match",), role="paragraph", html="<p>x</p>") -> Block:
    b = Block(id=f"p000-b{i:03d}", page=0, bbox=[50, 50 + 40 * i, 500, 80 + 40 * i], label="Text",
              role=role, html=html, text="Chandra text " * 5)
    b.check = Check(50.0, 50.0, list(flags), "layer text")
    b.flags = list(flags)
    return b


@pytest.fixture
def pdf(tmp_path):
    return make_pdf(tmp_path / "e.pdf", [[(60, 70 + 40 * i, f"Layer line {i}") for i in range(5)]])


def _no_key():
    raise AssertionError("key must not be read")


def _ok(content="Opus text", cost=0.01, calls=None):
    def t(body, key):
        if calls is not None:
            calls.append(body)
        assert key == "k"
        return 200, {"id": "g", "model": "m", "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": cost},
                     "choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
    return t


def test_dry_run_lists_flagged_prose_only_and_never_reads_key(pdf, tmp_path):
    blocks = [_block(0), _block(1, flags=()), _block(2, role="table_body"),
              _block(3, html="<table><tr><td>1</td></tr></table>"), _block(4, flags=("diacritics_mismatch",))]
    e = Escalator(pdf, "sha", cache_root=tmp_path / "c", key_reader=_no_key, transport=None)
    r = e.dry_run(blocks)
    assert [x["block_id"] for x in r["rows"]] == ["p000-b000", "p000-b004"]
    assert 0 < r["est_usd"] < 0.1 and r["to_call"] == 2


def test_run_applies_logs_cost_and_reuses_cache(pdf, tmp_path):
    calls: list = []
    e = Escalator(pdf, "sha", cache_root=tmp_path / "c", transport=_ok(calls=calls), key_reader=lambda: "k")
    b = _block(0)
    recs = e.run([b])
    assert recs[0]["status"] == "ok" and b.md == "Opus text" and "escalated" in b.flags
    assert b.escalation["chandra_md"] == "" and calls[0]["max_tokens"] > 1024
    led = [json.loads(x) for x in (tmp_path / "c/opus-ledger.jsonl").read_text().splitlines()]
    assert led[0]["cost"] == 0.01 and led[0]["pdf_sha"] == "sha"
    b2 = _block(0)
    recs2 = Escalator(pdf, "sha", cache_root=tmp_path / "c", transport=_ok(calls=calls), key_reader=_no_key).run([b2])
    assert recs2[0]["status"] == "cached" and len(calls) == 1 and b2.md == "Opus text"


def test_request_cap_skips(pdf, tmp_path):
    e = Escalator(pdf, "sha", cache_root=tmp_path / "c", req_cap=0.0001, transport=_ok(), key_reader=lambda: "k")
    assert e.run([_block(0)])[0]["status"].startswith("skipped: worst")


def test_paper_cap_counts_ledger_and_stops(pdf, tmp_path):
    root = tmp_path / "c"
    root.mkdir()
    (root / "opus-ledger.jsonl").write_text(json.dumps({"pdf_sha": "sha", "cost": 1.99}) + "\n"
                                            + json.dumps({"pdf_sha": "other", "cost": 5.0}) + "\n")
    e = Escalator(pdf, "sha", cache_root=root, transport=_ok(), key_reader=lambda: "k")
    recs = e.run([_block(0), _block(1)])
    assert all("paper cap" in r["status"] for r in recs)
    e2 = Escalator(pdf, "other2", cache_root=root, transport=_ok(), key_reader=lambda: "k")
    assert e2.run([_block(0)])[0]["status"] == "ok"


def test_http_402_stops_further_calls(pdf, tmp_path):
    calls = []

    def t(body, key):
        calls.append(1)
        return 402, {"error": {"message": "credit"}}
    e = Escalator(pdf, "sha", cache_root=tmp_path / "c", transport=t, key_reader=lambda: "k")
    recs = e.run([_block(0), _block(1), _block(2)])
    assert len(calls) == 1 and "402" in recs[0]["status"] and recs[2]["status"].startswith("skipped: HTTP 402")
    assert not (tmp_path / "c/opus-ledger.jsonl").exists()


# ---------------------------------------------------------------- headings and titles
def test_flagged_heading_in_dry_run(pdf, tmp_path):
    h = _block(0, flags=("diacritics_mismatch",), role="heading", html="<h2>Resume</h2>")
    r = Escalator(pdf, "sha", cache_root=tmp_path / "c", key_reader=_no_key).dry_run([h])
    assert [(x["block_id"], x["role"]) for x in r["rows"]] == [("p000-b000", "heading")]


@pytest.mark.parametrize("role,answer,md", [
    ("heading", "## **Résumé**", "Résumé"),
    ("title", "# **B**idirectional\nModels ", "**B**idirectional Models"),
    ("title", "**B**idirectional Models", "**B**idirectional Models")])
def test_heading_answer_normalised(pdf, tmp_path, role, answer, md):
    b = _block(0, flags=("diacritics_mismatch",), role=role, html="<h2>x</h2>")
    e = Escalator(pdf, "sha", cache_root=tmp_path / "c", transport=_ok(content=answer), key_reader=lambda: "k")
    assert e.run([b])[0]["status"] == "ok"
    assert b.md == md and b.text == md.replace("**", "")
