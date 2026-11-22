"""PKG-20261120-R2: swap re-validation checks, report and CLI. Fake transports only."""
from __future__ import annotations

import io
import json
import socket
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml

from paperparse.config import Config
from paperparse_ext import swapcheck as sc
from paperparse_ext.profiles import ModelProfile, load_profile

REPO = Path(__file__).resolve().parents[1]
QWEN = REPO / "profiles" / "qwen3.8-27b-q4kxl.yaml"


@pytest.fixture(autouse=True)
def no_sockets(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a test tried to open a socket")
    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(scope="module")
def page():
    return sc.make_test_page()


@pytest.fixture(scope="module")
def qwen():
    return load_profile(QWEN)


# --------------------------------------------------------------------------- fake server

def _scaled(box, scale, image_px):
    pw, ph = sc.PAGE_PT
    if scale == "0-1":
        fx, fy = 1 / pw, 1 / ph
    elif scale == "0-1000":
        fx, fy = 1000 / pw, 1000 / ph
    else:
        fx, fy = image_px[0] / pw, image_px[1] / ph
    return [box[0] * fx, box[1] * fy, box[2] * fx, box[3] * fy]


def _resp(content="", *, reasoning=None, finish="stop", usage=None, timings=None):
    msg = {"role": "assistant", "content": content}
    if reasoning is not None:
        msg["reasoning_content"] = reasoning
    out = {"choices": [{"message": msg, "finish_reason": finish}],
           "usage": usage if usage is not None else {"prompt_tokens": 20, "completion_tokens": 5}}
    if timings is not None:
        out["timings"] = timings
    return out


class FakeTransport:
    """Answers every check correctly for the Qwen3.8 profile; knobs break single checks."""

    def __init__(self, *, props="default", leak=False, bbox_scale="0-1000",
                 count_finish="length", raise_on=None, exc=None, no_usage=False):
        self._props = props
        self.leak, self.bbox_scale, self.count_finish = leak, bbox_scale, count_finish
        self.raise_on, self.exc, self.no_usage = raise_on, exc, no_usage
        self.bodies: list[dict] = []

    def props(self):
        if self._props == "default":
            return {"default_generation_settings": {"n_ctx": 32768}, "total_slots": 1,
                    "chat_template": "{% if enable_thinking %}...{% endif %}"}
        return self._props

    def chat(self, body):
        self.bodies.append(body)
        content = body["messages"][-1]["content"]
        has_image = isinstance(content, list)
        text = content[-1]["text"] if has_image else content
        if self.raise_on is not None and self.raise_on in text:
            raise self.exc
        think = body.get("chat_template_kwargs", {}).get("enable_thinking", False)
        if text == sc.THINK_PROMPT:
            answer = '{"answer": 5}'
            if self.leak and not think:
                answer = "<think>2+3=5</think>" + answer
            return _resp(answer, reasoning="2 plus 3 is 5" if think else None)
        if text == sc.ARRAY_PROMPT:
            return _resp(json.dumps({"items": [{"id": 1, "name": "apple"},
                                               {"id": 2, "name": "pear"},
                                               {"id": 3, "name": "plum"}]}))
        if text == sc.COUNT_PROMPT:
            return _resp("1, 2, 3, 4", finish=self.count_finish)
        if text == sc.BBOX_PROMPT:
            _, px, truth = sc.make_test_page()
            boxes = [{"label": w, "bbox_2d": _scaled(b, self.bbox_scale, px)}
                     for w, b in truth.items()]
            return _resp(json.dumps({"boxes": boxes}))
        if text == sc.IMAGE_PROMPT:
            usage = {"prompt_tokens": 1300 if has_image else 20, "completion_tokens": 1}
            return _resp("OK", usage={} if self.no_usage else usage)
        if text == sc.SPEED_PROMPT:
            return _resp("ALPHA BRAVO CHARLIE DELTA",
                         usage={"prompt_tokens": 1300, "completion_tokens": 50})
        raise AssertionError(f"unexpected prompt {text!r}")


def _by_name(results):
    return {r.name: r for r in results}


def _run(profile, transport):
    return _by_name(sc.run_checks(profile, transport, base_url="fake://"))


# --------------------------------------------------------------------------- test page

def test_test_page_deterministic_and_well_placed(page):
    png, px, truth = page
    assert png.startswith(b"\x89PNG")
    assert px == (1224, 1584)
    assert set(truth) == set(sc.WORDS)
    again = sc.make_test_page()
    assert again[0] == png and again[2] == truth
    w, h = sc.PAGE_PT
    for x0, y0, x1, y1 in truth.values():
        assert x0 >= 60 and y0 >= 60 and w - x1 >= 60 and h - y1 >= 60
    assert truth["ALPHA"][0] < truth["BRAVO"][0] and truth["ALPHA"][1] < truth["CHARLIE"][1]
    assert truth["BRAVO"][0] - truth["ALPHA"][2] >= 60
    assert truth["CHARLIE"][1] - truth["ALPHA"][3] >= 60


# --------------------------------------------------------------------------- detect_bbox_scale

@pytest.mark.parametrize("scale", ["0-1", "0-1000", "pixel"])
def test_detect_each_scale(page, scale):
    _, px, truth = page
    boxes = {w: tuple(_scaled(b, scale, px)) for w, b in truth.items()}
    detected, scores = sc.detect_bbox_scale(boxes, truth, sc.PAGE_PT, px)
    assert detected == scale
    assert scores[scale] > 0.99
    assert set(scores) == {"0-1", "0-1000", "pixel"}


def test_detect_missing_label_lowers_mean_by_quarter(page):
    _, px, truth = page
    boxes = {w: tuple(_scaled(b, "0-1000", px)) for w, b in truth.items()}
    _, full = sc.detect_bbox_scale(boxes, truth, sc.PAGE_PT, px)
    del boxes["CHARLIE"]
    detected, partial = sc.detect_bbox_scale(boxes, truth, sc.PAGE_PT, px)
    assert detected == "0-1000"
    assert partial["0-1000"] == pytest.approx(full["0-1000"] - 0.25, abs=1e-6)


def test_detect_reversed_corners(page):
    _, px, truth = page
    boxes = {}
    for w, b in truth.items():
        x0, y0, x1, y1 = _scaled(b, "pixel", px)
        boxes[w] = (x1, y1, x0, y0)
    detected, scores = sc.detect_bbox_scale(boxes, truth, sc.PAGE_PT, px)
    assert detected == "pixel" and scores["pixel"] > 0.99


def test_detect_tie_order(page):
    _, px, truth = page
    detected, scores = sc.detect_bbox_scale({}, truth, sc.PAGE_PT, px)
    assert detected == "0-1000" and all(v == 0 for v in scores.values())


# --------------------------------------------------------------------------- checks

def test_all_pass_for_correct_fake(qwen):
    t = FakeTransport()
    res = sc.run_checks(qwen, t, base_url="fake://")
    assert [r.name for r in res] == sc.CHECK_NAMES
    assert {r.name: r.status for r in res} == {n: "pass" for n in sc.CHECK_NAMES}
    by = _by_name(res)
    assert by["image_tokens"].measured == {"image_tokens": 1280, "image_px": [1224, 1584]}
    assert by["bbox_scale"].measured["detected"] == "0-1000"
    assert by["server_props"].measured == {"n_ctx": 32768, "total_slots": 1,
                                           "has_chat_template": True}
    # every body went out with cache_prompt off and the profile's kwarg switch
    assert all(b["cache_prompt"] is False and "chat_template_kwargs" in b for b in t.bodies)


def test_think_leak_fails(qwen):
    r = _run(qwen, FakeTransport(leak=True))
    assert r["think_off_json"].status == "fail"
    assert r["think_on_separated"].status == "pass"


def test_reasoning_with_thinking_off_fails_unless_always_on(qwen):
    class Reasoning(FakeTransport):
        def chat(self, body):
            out = super().chat(body)
            if body["messages"][-1]["content"] == sc.THINK_PROMPT:
                out["choices"][0]["message"]["reasoning_content"] = "hmm"
            return out
    assert sc.check_think_off_json(qwen, Reasoning()).status == "fail"
    always = qwen.model_copy(update={"thinking": qwen.thinking.model_copy(
        update={"mode": "always_on"})})
    assert sc.check_think_off_json(always, Reasoning()).status == "pass"


def test_think_on_empty_reasoning_warns(qwen):
    class NoReasoning(FakeTransport):
        def chat(self, body):
            out = super().chat(body)
            out["choices"][0]["message"].pop("reasoning_content", None)
            return out
    assert sc.check_think_on_separated(qwen, NoReasoning()).status == "warn"


def test_think_on_skipped_for_mode_none():
    p = ModelProfile(tag="t", family="f", thinking={"mode": "none"})
    t = FakeTransport()
    assert sc.check_think_on_separated(p, t).status == "skip"
    assert t.bodies == []


def test_bbox_wrong_scale_fails(qwen):
    r = _run(qwen, FakeTransport(bbox_scale="0-1"))
    assert r["bbox_scale"].status == "fail"
    assert r["bbox_scale"].measured["detected"] == "0-1"


def test_bbox_garbage_warns(qwen):
    class Garbage(FakeTransport):
        def chat(self, body):
            if body["messages"][-1]["content"][-1].get("text") == sc.BBOX_PROMPT:
                return _resp("not json")
            return super().chat(body)
    assert sc.check_bbox_scale(qwen, Garbage()).status == "warn"


def test_truncation_stop_fails(qwen):
    r = _run(qwen, FakeTransport(count_finish="stop"))
    assert r["truncation_signal"].status == "fail"


def test_props_none_fails(qwen):
    r = _run(qwen, FakeTransport(props=None))
    assert r["server_props"].status == "fail"


def test_props_n_ctx_min_and_template_warn(qwen):
    small = qwen.model_copy(update={"n_ctx_slot_min": 65536})
    assert sc.check_server_props(small, FakeTransport()).status == "fail"
    missing = FakeTransport(props={"total_slots": 1})
    assert sc.check_server_props(small, missing).status == "fail"
    no_kwarg = FakeTransport(props={"default_generation_settings": {"n_ctx": 4096},
                                    "chat_template": "{{ messages }}"})
    assert sc.check_server_props(qwen, no_kwarg).status == "warn"


def test_image_tokens_baseline_and_missing_usage(qwen):
    near = qwen.model_copy(update={"baseline": qwen.baseline.model_copy(
        update={"image_tokens_page_144dpi": 1200})})
    assert sc.check_image_tokens(near, FakeTransport()).status == "pass"
    far = qwen.model_copy(update={"baseline": qwen.baseline.model_copy(
        update={"image_tokens_page_144dpi": 800})})
    assert sc.check_image_tokens(far, FakeTransport()).status == "warn"
    assert sc.check_image_tokens(qwen, FakeTransport(no_usage=True)).status == "fail"


def test_speed_uses_timings_or_clock(qwen):
    ticks = iter([10.0, 12.0])
    r = sc.check_speed(qwen, FakeTransport(), clock=lambda: next(ticks))
    assert r.status == "pass"
    assert r.measured == {"wall_secs": 2.0, "completion_tokens": 50, "tokens_per_sec": 25.0}

    class Timed(FakeTransport):
        def chat(self, body):
            out = super().chat(body)
            out["timings"] = {"predicted_per_second": 31.5}
            return out
    ticks = iter([0.0, 1.0])
    r = sc.check_speed(qwen, Timed(), clock=lambda: next(ticks))
    assert r.measured["tokens_per_sec"] == 31.5


def test_http_error_in_chat_is_check_fail(qwen):
    t = FakeTransport(raise_on=sc.ARRAY_PROMPT, exc=RuntimeError("HTTP 500: boom"))
    r = _run(qwen, t)
    assert r["json_schema_array"].status == "fail"
    assert "HTTP 500" in r["json_schema_array"].detail
    assert r["speed"].status == "pass"


def test_unreachable_propagates(qwen):
    t = FakeTransport(raise_on=sc.THINK_PROMPT, exc=sc.ServerUnreachable("down"))
    with pytest.raises(sc.ServerUnreachable):
        sc.run_checks(qwen, t, base_url="fake://")


def test_array_wrong_length_fails(qwen):
    class Two(FakeTransport):
        def chat(self, body):
            if body["messages"][-1]["content"] == sc.ARRAY_PROMPT:
                return _resp('{"items": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}]}')
            return super().chat(body)
    assert sc.check_json_schema_array(qwen, Two()).status == "fail"


# --------------------------------------------------------------------------- report + CLI

def test_next_commands_tag_sanitised():
    cmds = sc.next_commands("org/model:v1 q4", "out/bench-config.yaml")
    assert cmds[0] == (".venv/bin/paperparse-bench run --system vlm_markdown --split dev "
                       "--run-id swap-org-model-v1-q4-vlm --config out/bench-config.yaml")
    assert "--system paperparse --split dev --run-id swap-org-model-v1-q4-pp " in cmds[1]
    assert "--system paperparse --split dev2 --run-id swap-org-model-v1-q4-pp-b " in cmds[2]


def _factory(transport):
    def make(base_url):
        assert base_url == "http://localhost:9931"  # default, but never dialled: fake only
        return transport
    return make


def test_main_all_pass_writes_report(tmp_path, qwen, capsys):
    out = tmp_path / "out"
    rc = sc.main(["--profile", str(QWEN), "--out", str(out)],
                 transport_factory=_factory(FakeTransport()))
    assert rc == 0
    cfg = yaml.safe_load((out / "bench-config.yaml").read_text())
    assert Config.model_validate(cfg).llm.model_tag == qwen.tag
    report = sc.SwapReport.model_validate_json((out / "report.json").read_text())
    assert [c.name for c in report.checks] == sc.CHECK_NAMES
    assert report.bench_config_path == str(out / "bench-config.yaml")
    md = (out / "report.md").read_text()
    for name in sc.CHECK_NAMES:
        assert name in md
    assert len(report.next_commands) == 3
    for cmd in report.next_commands:
        assert cmd in md
    printed = capsys.readouterr().out
    assert all(name in printed for name in sc.CHECK_NAMES)


def test_main_one_failure_returns_1(tmp_path):
    rc = sc.main(["--profile", str(QWEN), "--out", str(tmp_path)],
                 transport_factory=_factory(FakeTransport(count_finish="stop")))
    assert rc == 1


def test_main_unreachable_returns_2(tmp_path):
    t = FakeTransport(raise_on=sc.THINK_PROMPT, exc=sc.ServerUnreachable("down"))
    rc = sc.main(["--profile", str(QWEN), "--out", str(tmp_path)],
                 transport_factory=_factory(t))
    assert rc == 2


def test_main_dry_run_creates_no_transport(tmp_path, capsys):
    def boom(base_url):
        raise AssertionError("transport created in dry run")
    rc = sc.main(["--profile", str(QWEN), "--out", str(tmp_path), "--dry-run"],
                 transport_factory=boom)
    assert rc == 0
    assert (tmp_path / "bench-config.yaml").is_file()
    assert not (tmp_path / "report.json").exists()
    printed = capsys.readouterr().out
    assert all(name in printed for name in sc.CHECK_NAMES)
    assert "--split dev2" in printed


def test_main_default_out_dir(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    monkeypatch.chdir(tmp_path)
    rc = sc.main(["--profile", str(QWEN), "--dry-run"],
                 transport_factory=lambda u: (_ for _ in ()).throw(AssertionError()),
                 now=lambda: datetime(2026, 11, 20, 8, 9, 10, tzinfo=timezone.utc))
    assert rc == 0
    assert (tmp_path / "runs/swap-check/qwen3.8-27b-q4kxl/20261120T080910Z/bench-config.yaml"
            ).is_file()


# --------------------------------------------------------------------------- HttpTransport

class _FakeHTTPResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_http_transport_with_patched_urlopen(monkeypatch):
    seen = []

    def fake_urlopen(req, timeout=None):
        url = req if isinstance(req, str) else req.full_url
        seen.append((url, timeout, None if isinstance(req, str) else json.loads(req.data)))
        if url.endswith("/props"):
            return _FakeHTTPResponse(b'{"total_slots": 2}')
        return _FakeHTTPResponse(json.dumps(_resp("hi")).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    t = sc.HttpTransport("http://example.invalid:1/", timeout=30)
    assert t.props() == {"total_slots": 2}
    assert t.chat({"messages": []})["choices"][0]["message"]["content"] == "hi"
    assert seen[1][0] == "http://example.invalid:1/v1/chat/completions"
    assert seen[1][1] == 30 and seen[1][2] == {"messages": []}


def test_http_transport_errors(monkeypatch):
    def http_error(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 503, "busy", {}, io.BytesIO(b"loading"))

    monkeypatch.setattr(urllib.request, "urlopen", http_error)
    t = sc.HttpTransport("http://example.invalid:1")
    with pytest.raises(RuntimeError, match="503") as ei:
        t.chat({})
    assert not isinstance(ei.value, sc.ServerUnreachable)

    def refused(req, timeout=None):
        raise urllib.error.URLError(ConnectionRefusedError(111, "refused"))

    monkeypatch.setattr(urllib.request, "urlopen", refused)
    with pytest.raises(sc.ServerUnreachable):
        t.chat({})
    assert t.props() is None

    def timeout(req, timeout=None):
        raise TimeoutError("timed out")

    monkeypatch.setattr(urllib.request, "urlopen", timeout)
    with pytest.raises(sc.ServerUnreachable):
        t.chat({})
