"""Model-swap re-validation: test a ``ModelProfile``'s assumptions against a llama.cpp server.

Runs the checklist of docs/RESEARCH-20261120-models-escalation.md §A.3 (design §2.3) through a
``Transport`` (tests use fakes; ``HttpTransport`` talks to a real server), writes a report and
the benchmark commands to run next. It never runs a benchmark.
"""
from __future__ import annotations

import argparse
import functools
import json
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Protocol

import pymupdf
from pydantic import BaseModel, Field

from paperparse.llm.client import image_part
from paperparse.llm.schema_check import validate

from .profiles import ModelProfile, build_body, load_profile, write_bench_config

__all__ = [
    "Transport", "HttpTransport", "ServerUnreachable", "CheckResult", "SwapReport",
    "CHECK_NAMES", "SCALES", "make_test_page", "detect_bbox_scale", "run_checks",
    "check_server_props", "check_think_off_json", "check_think_on_separated",
    "check_json_schema_array", "check_truncation_signal", "check_bbox_scale",
    "check_image_tokens", "check_speed", "next_commands", "write_report", "main",
]

DEFAULT_BASE_URL = "http://localhost:9931"
CHECK_NAMES = ["server_props", "think_off_json", "think_on_separated", "json_schema_array",
               "truncation_signal", "bbox_scale", "image_tokens", "speed"]
SCALES = ("0-1000", "0-1", "pixel")  # also the tie-break order
WORDS = ("ALPHA", "BRAVO", "CHARLIE", "DELTA")
PAGE_PT = (612.0, 792.0)
FONT_SIZE = 28
MARGIN = 72.0
TEST_DPI = 144
IMAGE_TOKEN_TOLERANCE = 0.15
IOU_MIN = 0.5

Status = Literal["pass", "warn", "fail", "skip"]
Box = tuple[float, float, float, float]


# --------------------------------------------------------------------------- transport

class ServerUnreachable(RuntimeError):
    """Connection refused / timed out."""


class Transport(Protocol):
    def props(self) -> dict | None: ...      # GET /props JSON, None when unreachable
    def chat(self, body: dict) -> dict: ...  # POST /v1/chat/completions, raw JSON response


class HttpTransport:
    """Stdlib transport for a llama.cpp server."""

    def __init__(self, base_url: str, timeout: float = 600):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def props(self) -> dict | None:
        try:
            with urllib.request.urlopen(self.base_url + "/props",
                                        timeout=min(self.timeout, 10)) as r:
                data = json.loads(r.read())
        except Exception:
            return None
        return data if isinstance(data, dict) else None

    def chat(self, body: dict) -> dict:
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            try:
                text = e.read().decode("utf-8", "replace")[:500]
            except Exception:
                text = ""
            raise RuntimeError(f"HTTP {e.code}: {text}".rstrip(": ")) from e
        except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError) as e:
            raise ServerUnreachable(f"{self.base_url}: {e}") from e
        return json.loads(raw)


# --------------------------------------------------------------------------- results

class CheckResult(BaseModel):
    name: str
    status: Status
    detail: str = ""
    measured: dict[str, Any] = Field(default_factory=dict)


class SwapReport(BaseModel):
    profile_tag: str
    base_url: str
    checks: list[CheckResult]
    bench_config_path: str
    next_commands: list[str]


# --------------------------------------------------------------------------- helpers

def _message(response: dict) -> tuple[str, str, str | None, dict | None]:
    """``(content, reasoning_content, finish_reason, usage)`` of a chat response."""
    choice = (response.get("choices") or [{}])[0] or {}
    msg = choice.get("message") or {}
    return (msg.get("content") or "", msg.get("reasoning_content") or "",
            choice.get("finish_reason"), response.get("usage"))


def _user(text: str, png: bytes | None = None) -> list[dict]:
    if png is None:
        return [{"role": "user", "content": text}]
    return [{"role": "user", "content": [image_part(png), {"type": "text", "text": text}]}]


def _guarded(name: str):
    """Turn a non-``ServerUnreachable`` exception of a check into a ``fail`` result."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs) -> CheckResult:
            try:
                return fn(*args, **kwargs)
            except ServerUnreachable:
                raise
            except Exception as e:  # noqa: BLE001 - reported as the check's failure
                return CheckResult(name=name, status="fail",
                                   detail=f"request failed: {type(e).__name__}: {e}")
        return wrapper
    return deco


def _json_problems(content: str, schema: dict, leak_markers: list[str]) -> tuple[str | None, Any]:
    """First violated condition among parse / validate / leak, and the parsed value."""
    try:
        parsed = json.loads(content)
    except (ValueError, TypeError):
        return f"content is not JSON: {content[:80]!r}", None
    problems = validate(parsed, schema)
    if problems:
        return f"schema violation: {problems[0]}", parsed
    for m in leak_markers:
        if m in content:
            return f"leak marker {m!r} in content", parsed
    return None, parsed


# --------------------------------------------------------------------------- test page

@functools.lru_cache(maxsize=1)
def _test_page() -> tuple[bytes, tuple[int, int], tuple[tuple[str, Box], ...]]:
    doc = pymupdf.open()
    try:
        doc.new_page(width=PAGE_PT[0], height=PAGE_PT[1])
        page = doc[0]
        w, h = PAGE_PT
        top, bottom = MARGIN + FONT_SIZE, h - MARGIN - 20  # baselines
        for word, (x_left, y) in {
            "ALPHA": (True, top), "BRAVO": (False, top),
            "CHARLIE": (True, bottom), "DELTA": (False, bottom),
        }.items():
            width = pymupdf.get_text_length(word, fontname="helv", fontsize=FONT_SIZE)
            x = MARGIN if x_left else w - MARGIN - width
            page.insert_text((x, y), word, fontname="helv", fontsize=FONT_SIZE)
        truth: dict[str, Box] = {}
        for x0, y0, x1, y1, text, *_ in page.get_text("words"):
            if text in WORDS:
                truth[text] = (float(x0), float(y0), float(x1), float(y1))
        pix = page.get_pixmap(dpi=TEST_DPI)
        png = pix.tobytes("png")
        size = (pix.width, pix.height)
    finally:
        doc.close()
    return png, size, tuple((k, truth[k]) for k in WORDS)


def make_test_page() -> tuple[bytes, tuple[int, int], dict[str, Box]]:
    """One 612 x 792 pt page with four 28 pt words in the corners, rendered at 144 dpi.
    Returns ``(png_bytes, (width_px, height_px), {word: bbox_pt})``; deterministic."""
    png, size, truth = _test_page()
    return png, size, dict(truth)


# --------------------------------------------------------------------------- bbox scale

def _norm(b: Box) -> Box:
    x0, y0, x1, y1 = (float(v) for v in b)
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _to_points(b: Box, scale: str, page_pt: tuple[float, float],
               image_px: tuple[int, int]) -> Box:
    pw, ph = page_pt
    if scale == "0-1":
        fx, fy = pw, ph
    elif scale == "0-1000":
        fx, fy = pw / 1000.0, ph / 1000.0
    else:  # pixel
        fx, fy = pw / image_px[0], ph / image_px[1]
    return (b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy)


def detect_bbox_scale(boxes: dict[str, Box], truth_pt: dict[str, Box],
                      page_pt: tuple[float, float], image_px: tuple[int, int]
                      ) -> tuple[str, dict[str, float]]:
    """The scale (``0-1000``, ``0-1``, ``pixel``) under which the answered boxes best match
    the truth (mean IoU over the truth labels; a missing label counts 0). Ties resolve in
    the order ``0-1000``, ``0-1``, ``pixel``."""
    scores: dict[str, float] = {}
    labels = list(truth_pt)
    for scale in SCALES:
        total = 0.0
        for label in labels:
            if label in boxes:
                total += _iou(_norm(_to_points(_norm(boxes[label]), scale, page_pt, image_px)),
                              _norm(truth_pt[label]))
        scores[scale] = total / len(labels) if labels else 0.0
    best = SCALES[0]
    for scale in SCALES[1:]:
        if scores[scale] > scores[best]:
            best = scale
    return best, scores


# --------------------------------------------------------------------------- checks

THINK_SCHEMA = {"type": "object", "properties": {"answer": {"type": "integer"}},
                "required": ["answer"], "additionalProperties": False}
THINK_PROMPT = "What is 2 + 3? Answer as JSON."
ARRAY_SCHEMA = {
    "type": "object",
    "properties": {"items": {
        "type": "array", "minItems": 3, "maxItems": 3,
        "items": {"type": "object",
                  "properties": {"id": {"type": "integer"}, "name": {"type": "string"}},
                  "required": ["id", "name"]},
    }},
    "required": ["items"],
}
ARRAY_PROMPT = "List three fruits with ids 1, 2, 3 as JSON."
COUNT_PROMPT = "Count from 1 to 200, separated by commas."
BBOX_PROMPT = "Locate the words ALPHA, BRAVO, CHARLIE and DELTA on this page. Return JSON."
IMAGE_PROMPT = "Reply with OK."
SPEED_PROMPT = "Transcribe all text on this page."


def bbox_schema(field: str) -> dict:
    return {
        "type": "object",
        "properties": {"boxes": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "label": {"type": "string", "enum": list(WORDS)},
                field: {"type": "array", "items": {"type": "number"},
                        "minItems": 4, "maxItems": 4},
            },
            "required": ["label", field],
        }}},
        "required": ["boxes"],
    }


def check_server_props(profile: ModelProfile, transport: Transport) -> CheckResult:
    name = "server_props"
    props = transport.props()
    if props is None:
        return CheckResult(name=name, status="fail",
                           detail="no /props; not a llama.cpp server or unreachable")
    gen = props.get("default_generation_settings")
    n_ctx = gen.get("n_ctx") if isinstance(gen, dict) else None
    template = props.get("chat_template")
    measured = {"n_ctx": n_ctx, "total_slots": props.get("total_slots"),
                "has_chat_template": bool(template)}
    if profile.n_ctx_slot_min is not None and (
            not isinstance(n_ctx, (int, float)) or n_ctx < profile.n_ctx_slot_min):
        return CheckResult(name=name, status="fail", measured=measured,
                           detail=f"n_ctx per slot {n_ctx} < required {profile.n_ctx_slot_min}")
    if (profile.thinking.mode == "chat_template_kwargs" and isinstance(template, str)
            and template and profile.thinking.kwarg not in template):
        return CheckResult(name=name, status="warn", measured=measured,
                           detail=f"chat template does not mention {profile.thinking.kwarg!r}")
    return CheckResult(name=name, status="pass", measured=measured, detail="ok")


@_guarded("think_off_json")
def check_think_off_json(profile: ModelProfile, transport: Transport) -> CheckResult:
    name = "think_off_json"
    body = build_body(profile, _user(THINK_PROMPT), think=False, max_tokens=64,
                      json_schema=THINK_SCHEMA)
    content, reasoning, finish, _ = _message(transport.chat(body))
    measured = {"finish_reason": finish, "reasoning_chars": len(reasoning)}
    problem, _ = _json_problems(content, THINK_SCHEMA, profile.thinking.leak_markers)
    if problem is None and profile.thinking.mode != "always_on" and reasoning:
        problem = "reasoning_content is non-empty with thinking off"
    if problem:
        return CheckResult(name=name, status="fail", detail=problem, measured=measured)
    return CheckResult(name=name, status="pass", detail="ok", measured=measured)


@_guarded("think_on_separated")
def check_think_on_separated(profile: ModelProfile, transport: Transport) -> CheckResult:
    name = "think_on_separated"
    if profile.thinking.mode == "none":
        return CheckResult(name=name, status="skip", detail="thinking.mode is none")
    body = build_body(profile, _user(THINK_PROMPT), think=True, max_tokens=1024,
                      json_schema=THINK_SCHEMA)
    content, reasoning, finish, _ = _message(transport.chat(body))
    measured = {"finish_reason": finish, "reasoning_chars": len(reasoning)}
    problem, _ = _json_problems(content, THINK_SCHEMA, profile.thinking.leak_markers)
    if problem:
        return CheckResult(name=name, status="fail", detail=problem, measured=measured)
    if not reasoning:
        return CheckResult(name=name, status="warn", measured=measured,
                           detail="reasoning_content is empty with thinking on")
    return CheckResult(name=name, status="pass", detail="ok", measured=measured)


@_guarded("json_schema_array")
def check_json_schema_array(profile: ModelProfile, transport: Transport) -> CheckResult:
    name = "json_schema_array"
    body = build_body(profile, _user(ARRAY_PROMPT), think=False, max_tokens=256,
                      json_schema=ARRAY_SCHEMA)
    content, _, finish, _ = _message(transport.chat(body))
    measured = {"finish_reason": finish}
    problem, parsed = _json_problems(content, ARRAY_SCHEMA, [])
    # schema_check.validate ignores minItems / maxItems: check the length here.
    if problem is None and len(parsed["items"]) != 3:
        problem = f"schema violation: $.items has {len(parsed['items'])} items, expected 3"
    if problem:
        return CheckResult(name=name, status="fail", detail=problem, measured=measured)
    return CheckResult(name=name, status="pass", detail="ok", measured=measured)


@_guarded("truncation_signal")
def check_truncation_signal(profile: ModelProfile, transport: Transport) -> CheckResult:
    name = "truncation_signal"
    body = build_body(profile, _user(COUNT_PROMPT), think=False, max_tokens=8,
                      json_schema=None)
    _, _, finish, _ = _message(transport.chat(body))
    measured = {"finish_reason": finish}
    if finish == "length":
        return CheckResult(name=name, status="pass", detail="ok", measured=measured)
    return CheckResult(name=name, status="fail", measured=measured,
                       detail=f"finish_reason {finish!r} at max_tokens 8, expected 'length'")


def _answered_boxes(parsed: Any, field: str) -> dict[str, Box]:
    out: dict[str, Box] = {}
    if not isinstance(parsed, dict) or not isinstance(parsed.get("boxes"), list):
        return out
    for item in parsed["boxes"]:
        if not isinstance(item, dict):
            continue
        label, box = item.get("label"), item.get(field)
        if (label in WORDS and label not in out and isinstance(box, list) and len(box) == 4
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box)):
            out[label] = tuple(float(v) for v in box)  # type: ignore[assignment]
    return out


@_guarded("bbox_scale")
def check_bbox_scale(profile: ModelProfile, transport: Transport) -> CheckResult:
    name = "bbox_scale"
    png, image_px, truth = make_test_page()
    field = profile.bbox.field
    body = build_body(profile, _user(BBOX_PROMPT, png), think=False, max_tokens=400,
                      json_schema=bbox_schema(field))
    content, _, _, _ = _message(transport.chat(body))
    try:
        parsed = json.loads(content)
    except (ValueError, TypeError):
        parsed = None
    boxes = _answered_boxes(parsed, field)
    detected, scores = detect_bbox_scale(boxes, truth, PAGE_PT, image_px)
    measured = {"detected": detected, "mean_iou": {k: round(v, 4) for k, v in scores.items()},
                "answered": sorted(boxes)}
    best = scores[detected]
    if detected == profile.bbox.scale and best >= IOU_MIN:
        return CheckResult(name=name, status="pass", measured=measured,
                           detail=f"scale {detected}, mean IoU {best:.2f}")
    if detected != profile.bbox.scale and best >= IOU_MIN:
        return CheckResult(name=name, status="fail", measured=measured,
                           detail=f"model answers on scale {detected} (mean IoU {best:.2f}), "
                                  f"profile says {profile.bbox.scale}")
    extra = "" if parsed is not None else " (content is not JSON)"
    return CheckResult(name=name, status="warn", measured=measured,
                       detail=f"no scale reaches IoU {IOU_MIN}{extra}")


@_guarded("image_tokens")
def check_image_tokens(profile: ModelProfile, transport: Transport) -> CheckResult:
    name = "image_tokens"
    png, image_px, _ = make_test_page()
    with_img = transport.chat(build_body(profile, _user(IMAGE_PROMPT, png), think=False,
                                         max_tokens=8, json_schema=None))
    text_only = transport.chat(build_body(profile, _user(IMAGE_PROMPT), think=False,
                                          max_tokens=8, json_schema=None))
    pa = (_message(with_img)[3] or {}).get("prompt_tokens")
    pb = (_message(text_only)[3] or {}).get("prompt_tokens")
    if not isinstance(pa, int) or not isinstance(pb, int):
        return CheckResult(name=name, status="fail", measured={"image_px": list(image_px)},
                           detail="usage.prompt_tokens missing from a response")
    tokens = pa - pb
    measured = {"image_tokens": tokens, "image_px": list(image_px)}
    ref = profile.baseline.image_tokens_page_144dpi
    if ref is not None and abs(tokens - ref) > IMAGE_TOKEN_TOLERANCE * ref:
        return CheckResult(name=name, status="warn", measured=measured,
                           detail=f"{tokens} image tokens vs baseline {ref} (> 15 % off)")
    return CheckResult(name=name, status="pass", measured=measured,
                       detail=f"{tokens} image tokens per 144 dpi page")


@_guarded("speed")
def check_speed(profile: ModelProfile, transport: Transport, *,
                clock: Callable[[], float] = time.perf_counter) -> CheckResult:
    name = "speed"
    png, _, _ = make_test_page()
    body = build_body(profile, _user(SPEED_PROMPT, png), think=False, max_tokens=512,
                      json_schema=None)
    t0 = clock()
    response = transport.chat(body)
    wall = clock() - t0
    usage = _message(response)[3] or {}
    completion = usage.get("completion_tokens")
    timings = response.get("timings") if isinstance(response.get("timings"), dict) else {}
    tps = timings.get("predicted_per_second")
    if tps is None and isinstance(completion, (int, float)) and wall > 0:
        tps = completion / wall
    measured = {"wall_secs": round(wall, 3), "completion_tokens": completion,
                "tokens_per_sec": tps}
    tps_s = f"{tps:.1f}" if isinstance(tps, (int, float)) else "?"
    return CheckResult(name=name, status="pass", measured=measured,
                       detail=f"{wall:.1f} s wall, {tps_s} tokens/s")


def run_checks(profile: ModelProfile, transport: Transport, *, base_url: str,
               clock: Callable[[], float] = time.perf_counter) -> list[CheckResult]:
    """All eight checks in order. ``ServerUnreachable`` propagates. ``base_url`` is only
    informational (the transport already knows where to talk)."""
    del base_url
    return [
        check_server_props(profile, transport),
        check_think_off_json(profile, transport),
        check_think_on_separated(profile, transport),
        check_json_schema_array(profile, transport),
        check_truncation_signal(profile, transport),
        check_bbox_scale(profile, transport),
        check_image_tokens(profile, transport),
        check_speed(profile, transport, clock=clock),
    ]


# --------------------------------------------------------------------------- report

def safe_tag(tag: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "-", tag)


def next_commands(tag: str, bench_config_path: str) -> list[str]:
    t = safe_tag(tag)
    base = ".venv/bin/paperparse-bench run"
    return [
        f"{base} --system vlm_markdown --split dev --run-id swap-{t}-vlm --config {bench_config_path}",
        f"{base} --system paperparse --split dev --run-id swap-{t}-pp --config {bench_config_path}",
        f"{base} --system paperparse --split dev2 --run-id swap-{t}-pp-b --config {bench_config_path}",
    ]


def _cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def write_report(report: SwapReport, out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jp, mp = out / "report.json", out / "report.md"
    jp.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    lines = [
        f"# Swap check: {report.profile_tag}", "",
        f"Server: `{report.base_url}`  ",
        f"Bench config: `{report.bench_config_path}`", "",
        "| check | status | detail | measured |",
        "|---|---|---|---|",
    ]
    for c in report.checks:
        lines.append(f"| {c.name} | {c.status} | {_cell(c.detail)} | "
                     f"{_cell(json.dumps(c.measured, sort_keys=True))} |")
    lines += ["", "## Next commands", "", "```", *report.next_commands, "```", ""]
    mp.write_text("\n".join(lines), encoding="utf-8")
    return jp, mp


# --------------------------------------------------------------------------- CLI

def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="swap_check.py",
        description="Re-validate a model profile's assumptions against a llama.cpp server.")
    ap.add_argument("--profile", required=True, type=Path)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--out", type=Path, default=None,
                    help="default runs/swap-check/<tag>/<UTC yyyymmddTHHMMSSZ>")
    ap.add_argument("--dry-run", action="store_true",
                    help="write bench-config.yaml and print the plan; contact no server")
    return ap


def main(argv: list[str] | None = None, *,
         transport_factory: Callable[[str], Transport] = HttpTransport,
         clock: Callable[[], float] = time.perf_counter,
         now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> int:
    args = _parser().parse_args(argv)
    profile = load_profile(args.profile)
    out = args.out or (Path("runs") / "swap-check" / safe_tag(profile.tag)
                       / now().strftime("%Y%m%dT%H%M%SZ"))
    cfg_path = write_bench_config(profile, Path(out) / "bench-config.yaml")
    commands = next_commands(profile.tag, str(cfg_path))

    if args.dry_run:
        print(f"profile {profile.tag}: dry run, no server contacted")
        print("checks: " + ", ".join(CHECK_NAMES))
        print(f"bench config: {cfg_path}")
        for c in commands:
            print(c)
        return 0

    transport = transport_factory(args.base_url)
    try:
        checks = run_checks(profile, transport, base_url=args.base_url, clock=clock)
    except ServerUnreachable as e:
        print(f"server unreachable: {e}", file=sys.stderr)
        return 2
    report = SwapReport(profile_tag=profile.tag, base_url=args.base_url, checks=checks,
                        bench_config_path=str(cfg_path), next_commands=commands)
    jp, mp = write_report(report, out)
    for c in checks:
        print(f"{c.status:4s}  {c.name}: {c.detail}")
    print(f"report: {mp}")
    return 1 if any(c.status == "fail" for c in checks) else 0
