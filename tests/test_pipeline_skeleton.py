"""Pipeline skeleton: stage order, naive end-to-end parse, failure handling, CLI (package 07)."""

from __future__ import annotations

import functools
import io
import json
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

import paperparse
from paperparse import cli, pipeline
from paperparse.config import Config
from paperparse.llm import FakeLLM, LLMClient, LLMUnavailable
from paperparse.model import Document
from paperparse.pdf.extract import extract
from paperparse.pipeline import STAGES, build_llm, parse
from paperparse.stages import extract as extract_stage
from paperparse.stages import metadata as metadata_stage
from paperparse.stages import tables as tables_stage

STAGE_NAMES = ["extract", "segment", "rule_roles", "page_layout", "figures", "tables",
               "equations", "footnotes", "flow", "references", "citations", "metadata",
               "insights", "inline_math", "verify"]
# PKG-116: with `inline_math.source` "off" (default) the stage records no method, so that
# the document is byte-identical to the one without the stage
SILENT_WHEN_OFF = {"inline_math"}

NO_LLM = Config(use_llm=False)


def dead_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def check_structure(doc: Document, pdf: Path) -> None:
    assert doc.schema_version == "1.0"
    atom_ids = [ln.id for p in extract(pdf).pages for ln in p.lines]
    block_ids = [lid for b in doc.blocks for lid in b.line_ids]
    assert sorted(block_ids) == sorted(atom_ids)
    assert len(set(block_ids)) == len(block_ids)
    orders = sorted(b.order for b in doc.blocks if b.order is not None)
    assert orders == list(range(len(orders)))
    assert [(b.page, b.id) for b in doc.blocks] == sorted((b.page, b.id) for b in doc.blocks)


# ---------------------------------------------------------------- stage table

def test_stage_order_and_modules():
    assert [n for n, _ in STAGES] == STAGE_NAMES
    for name, mod in STAGES:
        assert mod.NAME == name
        assert callable(mod.run)


# ---------------------------------------------------------------- end to end

def test_cli_synth_two_col(synth_two_col, tmp_path, capsys):
    pdf, _ = synth_two_col
    out = tmp_path / "out.json"
    rc = cli.main(["parse", str(pdf), "-o", str(out), "--no-llm"])
    assert rc == 0
    err = capsys.readouterr().err
    assert len([ln for ln in err.splitlines() if ln.strip()]) == 15  # one progress line per stage (PKG-116 adds inline_math)
    doc = Document.from_json(out)
    assert len(doc.pages) == 2
    assert doc.source.n_pages == 2 and doc.source.has_text_layer
    assert [p.index for p in doc.pages] == [0, 1]
    assert all(p.layout_source == "rules" and p.zones for p in doc.pages)  # zones: segment (pkg 16)
    check_structure(doc, pdf)
    assert doc.pipeline.version == paperparse.__version__


def test_cli_quiet(synth_two_col, tmp_path, capsys):
    pdf, _ = synth_two_col
    rc = cli.main(["parse", str(pdf), "-o", str(tmp_path / "o.json"), "--no-llm", "--quiet"])
    assert rc == 0
    assert capsys.readouterr().err == ""


@pytest.mark.needs_paper
def test_attention_end_to_end(attention_pdf, tmp_path):
    out = tmp_path / "att.json"
    t0 = time.perf_counter()
    rc = cli.main(["parse", str(attention_pdf), "-o", str(out), "--no-llm", "--quiet"])
    secs = time.perf_counter() - t0
    assert rc == 0
    assert secs < 20
    doc = Document.from_json(out)
    assert len(doc.pages) == 15
    assert len(doc.blocks) > 100
    assert "lukaszkaiser@google.com" in doc.flow_text()
    check_structure(doc, attention_pdf)


def test_stage_methods_cover_all_stages(synth_two_col):
    doc = parse(synth_two_col[0], NO_LLM)
    sm = doc.pipeline.stage_methods
    assert sorted(sm) == sorted(set(STAGE_NAMES) - SILENT_WHEN_OFF)
    assert sm["extract"] == "rules" and sm["verify"] == "rules"
    assert sm["segment"] == "rules" and sm["flow"] == "rules"
    assert sm["rule_roles"] == "rules" and sm["page_layout"] == "rules"
    assert sm["figures"] == "rules"
    assert sm["footnotes"] == "rules" and sm["metadata"] == "rules"
    assert sm["equations"] == "rules" and sm["citations"] == "rules"
    stubs = set(STAGE_NAMES) - {"extract", "segment", "rule_roles", "page_layout", "figures",
                                "equations", "footnotes", "flow", "references", "citations",
                                "metadata",
                                "insights", "tables", "verify"} - SILENT_WHEN_OFF
    assert sm["tables"] == "skipped"  # no LLM -> tables_skipped_no_llm (PKG-20)
    assert sm["insights"] == "skipped"  # no LLM -> insights_skipped (PKG-27)
    assert all(sm[n] == "skipped" for n in stubs)
    not_impl = {d.stage for d in doc.diagnostics if d.code == "stage_not_implemented"}
    assert not_impl == stubs
    assert all(d.severity == "info" for d in doc.diagnostics
               if d.code == "stage_not_implemented")


def test_pipeline_info_without_llm(synth_two_col):
    cfg = Config(use_llm=False)
    doc = parse(synth_two_col[0], cfg)
    assert doc.pipeline.config_hash == cfg.config_hash()
    assert doc.pipeline.model_tag is None
    assert doc.pipeline.llm_stats == {}
    assert not any(d.code == "llm_unavailable" for d in doc.diagnostics)


def test_fake_llm_not_called(synth_two_col):
    fake = FakeLLM([])  # page_layout (the one implemented LLM stage) is skipped
    doc = parse(synth_two_col[0],
                Config(stages={"skip": ["page_layout", "metadata", "references", "insights",
                                         "tables"]}), llm=fake)
    assert fake.calls == []
    assert doc.pipeline.model_tag == Config().llm.model_tag
    assert doc.pipeline.llm_stats == {}


def test_progress_callback(synth_two_col):
    seen: list[tuple[str, float, str]] = []
    cfg = Config(use_llm=False, stages={"skip": ["metadata"]})
    parse(synth_two_col[0], cfg, progress=lambda n, s, m: seen.append((n, s, m)))
    assert [n for n, _, _ in seen] == STAGE_NAMES
    assert all(s >= 0 for _, s, _ in seen)
    assert dict((n, m) for n, _, m in seen)["metadata"] == "skipped"
    assert dict((n, m) for n, _, m in seen)["segment"] == "rules"


# ---------------------------------------------------------------- failures

def test_stage_crash_is_contained(synth_two_col, monkeypatch, tmp_path):
    def boom(ctx):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(tables_stage, "run", boom)
    doc = parse(synth_two_col[0], NO_LLM)
    assert isinstance(doc, Document)
    crashed = [d for d in doc.diagnostics if d.code == "stage_crashed"]
    assert len(crashed) == 1
    assert crashed[0].severity == "error" and crashed[0].stage == "tables"
    assert "tables" in crashed[0].message and "kaboom" in crashed[0].message
    assert doc.pipeline.stage_methods["tables"] == "crashed"
    assert doc.pipeline.stage_methods["verify"] == "rules"  # later stages still ran
    assert any(b.order is not None for b in doc.blocks)

    out = tmp_path / "o.json"
    assert cli.main(["parse", str(synth_two_col[0]), "-o", str(out), "--no-llm",
                     "--quiet"]) == 0
    assert cli.main(["parse", str(synth_two_col[0]), "-o", str(out), "--no-llm",
                     "--quiet", "--strict"]) == 2
    assert out.exists()


def test_strict_without_errors_exits_zero(synth_two_col, tmp_path):
    assert cli.main(["parse", str(synth_two_col[0]), "-o", str(tmp_path / "o.json"),
                     "--no-llm", "--quiet", "--strict"]) == 0


def test_extract_crash_is_reraised(synth_two_col, monkeypatch):
    def boom(ctx):
        raise RuntimeError("no pdf")

    monkeypatch.setattr(extract_stage, "run", boom)
    with pytest.raises(RuntimeError, match="no pdf"):
        parse(synth_two_col[0], NO_LLM)


def test_no_text_layer_warning(tmp_path):
    # a "scan": one full-page image and no text (package 04's rule for "none")
    buf = io.BytesIO()
    Image.new("RGB", (60, 80), "white").save(buf, format="PNG")
    pdf = tmp_path / "scan.pdf"
    d = pymupdf.open()
    page = d.new_page()
    page.insert_image(page.rect, stream=buf.getvalue())
    d.save(pdf)
    d.close()
    doc = parse(pdf, NO_LLM)
    warns = [x for x in doc.diagnostics if x.code == "no_text_layer"]
    assert len(warns) == 1 and warns[0].severity == "warn" and warns[0].page == 0
    assert warns[0].stage == "extract"
    assert doc.source.has_text_layer is False
    assert doc.blocks == []


# ---------------------------------------------------------------- skipping

def test_skip_insights_via_cli(synth_two_col, tmp_path):
    out = tmp_path / "o.json"
    rc = cli.main(["parse", str(synth_two_col[0]), "-o", str(out), "--no-llm", "--quiet",
                   "--skip", "insights,metadata"])
    assert rc == 0
    doc = Document.from_json(out)
    assert doc.pipeline.stage_methods["insights"] == "skipped"
    assert doc.pipeline.stage_methods["metadata"] == "skipped"
    assert not any(d.code == "stage_not_implemented" and d.stage in {"insights", "metadata"}
                   for d in doc.diagnostics)
    assert len(doc.pipeline.stage_methods) == 14


@pytest.mark.parametrize("name", ["extract", "segment", "flow"])
def test_unskippable_stages_raise(synth_two_col, monkeypatch, name):
    ran: list[str] = []
    monkeypatch.setattr(extract_stage, "run", lambda ctx: ran.append("extract"))
    with pytest.raises(ValueError):
        parse(synth_two_col[0], Config(use_llm=False, stages={"skip": [name]}))
    assert ran == []


def test_skip_extract_via_cli_raises(synth_two_col, tmp_path):
    with pytest.raises(ValueError):
        cli.main(["parse", str(synth_two_col[0]), "-o", str(tmp_path / "o.json"),
                  "--no-llm", "--quiet", "--skip", "extract"])


# ---------------------------------------------------------------- LLM wiring

def test_llm_unavailable_warning(synth_two_col, tmp_path):
    # Server down, default cache mode: the client is kept (cache hits are served) and the
    # warning is emitted. The stub stages make no LLM calls.
    cfg = Config(use_llm=True, llm={"base_url": f"http://127.0.0.1:{dead_port()}",
                                    "cache_dir": str(tmp_path / "cache")})
    doc = parse(synth_two_col[0], cfg)
    warns = [d for d in doc.diagnostics if d.code == "llm_unavailable"]
    assert len(warns) == 1 and warns[0].severity == "warn"
    assert doc.pipeline.model_tag == cfg.llm.model_tag
    assert doc.pipeline.llm_stats == {}


def test_llm_unavailable_cache_off_drops_client(synth_two_col, tmp_path):
    cfg = Config(llm={"base_url": f"http://127.0.0.1:{dead_port()}",
                      "cache_dir": str(tmp_path / "cache"), "cache_mode": "off"})
    doc = parse(synth_two_col[0], cfg)
    warns = [d for d in doc.diagnostics if d.code == "llm_unavailable"]
    assert len(warns) == 1 and warns[0].severity == "warn"
    assert doc.pipeline.model_tag is None


def test_build_llm_variants(tmp_path):
    assert build_llm(Config(use_llm=False)) == (None, None)
    port = dead_port()

    def cfg(mode: str) -> Config:
        return Config(llm={"base_url": f"http://127.0.0.1:{port}", "cache_dir": str(tmp_path),
                           "cache_mode": mode})

    for mode in ("rw", "refresh"):
        client, reason = build_llm(cfg(mode))
        assert reason == "llm_unavailable" and isinstance(client, LLMClient)
        assert client.cache.mode == mode
    assert build_llm(cfg("off")) == (None, "llm_unavailable")
    ro = cfg("ro")
    client, reason = build_llm(ro)
    assert reason is None and isinstance(client, LLMClient)
    assert client.model_tag == ro.llm.model_tag and client.cache.mode == "ro"


# A stand-in LLM stage: two schema-constrained calls, rule fallback when unavailable.
TITLE_SCHEMA = {"type": "object", "properties": {"title": {"type": "string"}},
                "required": ["title"], "additionalProperties": False}


def _llm_stage(ctx):
    try:
        for q in ("title?", "subtitle?"):
            r = ctx.llm.chat([{"role": "user", "content": q}], stage="metadata",
                             prompt_version="metadata/test", json_schema=TITLE_SCHEMA)
            assert r.parsed == {"title": "T"}
        ctx.stage_methods["metadata"] = "vlm"
    except LLMUnavailable:
        ctx.diag("warn", "metadata_fallback", "LLM unavailable", stage="metadata")
        ctx.stage_methods["metadata"] = "rules"


class _ChatStub:
    """Minimal llama.cpp stand-in: /health and /v1/chat/completions."""

    def __init__(self) -> None:
        stub = self
        self.posts = 0

        class Handler(BaseHTTPRequestHandler):
            def _send(self, data: bytes) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                self._send(b"{}")

            def do_POST(self) -> None:  # noqa: N802
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                stub.posts += 1
                self._send(json.dumps({
                    "choices": [{"message": {"content": '{"title": "T"}'},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}}).encode())

            def log_message(self, *a: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02},
                         daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def test_server_down_serves_cache_then_falls_back(synth_two_col, tmp_path, monkeypatch):
    monkeypatch.setattr(metadata_stage, "run", _llm_stage)
    monkeypatch.setattr(pipeline, "LLMClient",
                        functools.partial(LLMClient, sleep=lambda s: None))
    cache_dir = str(tmp_path / "cache")
    # only the stand-in stage talks to the server
    skip = {"skip": ["page_layout", "references", "insights", "tables"]}

    stub = _ChatStub()
    try:
        up = parse(synth_two_col[0], Config(llm={"base_url": stub.url, "cache_dir": cache_dir},
                                            stages=skip))
    finally:
        stub.close()
    assert stub.posts == 2
    assert up.pipeline.stage_methods["metadata"] == "vlm"
    assert up.pipeline.llm_stats["metadata"]["calls"] == 2
    assert not any(d.code == "llm_unavailable" for d in up.diagnostics)

    # server stopped, same cache: every call is a hit
    down = f"http://127.0.0.1:{dead_port()}"
    doc = parse(synth_two_col[0], Config(llm={"base_url": down, "cache_dir": cache_dir},
                                         stages=skip))
    st = doc.pipeline.llm_stats["metadata"]
    assert st["calls"] == st["cached"] == 2
    assert doc.pipeline.stage_methods["metadata"] == "vlm"
    warns = [d for d in doc.diagnostics if d.code == "llm_unavailable"]
    assert len(warns) == 1 and warns[0].severity == "warn"

    # server stopped, empty cache: the stage falls back and the parse succeeds
    doc = parse(synth_two_col[0], Config(llm={"base_url": down,
                                              "cache_dir": str(tmp_path / "empty")},
                                         stages=skip))
    assert doc.pipeline.stage_methods["metadata"] == "rules"
    codes = [d.code for d in doc.diagnostics]
    assert "llm_unavailable" in codes and "metadata_fallback" in codes
    assert "stage_crashed" not in codes
    check_structure(doc, synth_two_col[0])


def test_cli_config_overrides(tmp_path):
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text("stages:\n  skip: [metadata]\nlayout_dpi: 100\n", encoding="utf-8")
    args = cli._build_parser().parse_args(
        ["parse", "x.pdf", "-o", "y.json", "--config", str(cfg_file), "--no-llm",
         "--cache-mode", "ro", "--skip", "insights", "--strict"])
    cfg = cli._config_from_args(args)
    assert cfg.use_llm is False and cfg.llm.cache_mode == "ro" and cfg.strict is True
    assert cfg.stages.skip == ["metadata", "insights"] and cfg.layout_dpi == 100
    # defaults are not mutated
    assert Config().stages.skip == []


def test_python_m_cli(synth_two_col, tmp_path):
    out = tmp_path / "o.json"
    r = subprocess.run([sys.executable, "-m", "paperparse.cli", "parse", str(synth_two_col[0]),
                        "-o", str(out), "--no-llm"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "segment" in r.stderr
    assert Document.from_json(out).schema_version == "1.0"


def test_pipeline_does_not_import_pymupdf_directly():
    for mod in (pipeline, cli):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        assert "pymupdf" not in src and "fitz" not in src
