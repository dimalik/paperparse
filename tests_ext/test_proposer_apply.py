"""PKG-116 phase X: `paperparse_ext.proposer.apply` runs the stage on stored documents."""

from __future__ import annotations

import json

import yaml

from paperparse.model import (Block, Document, FontSummary, Page, PipelineInfo, Provenance,
                              SourceInfo)
from paperparse_ext.proposer.apply import apply_document, main

SHA = "ab" * 32
MAN = {"model": "ocr-x", "display_name": "OCR X", "source": "org/ocr-x", "revision": "r1",
       "license_name": "L", "license_url": "https://example.org/L", "license_sha256": None}


def _doc() -> Document:
    d = Document.empty(SourceInfo(path="x.pdf", sha256=SHA, n_pages=1, pdf_metadata={},
                                  has_text_layer=True),
                       PipelineInfo(version="0", model_tag=None, config_hash="h",
                                    prompt_versions={}, stage_methods={}, llm_stats={}))
    d.pages = [Page(index=0, width=600, height=800, rotation=0, text_layer="native", zones=[])]
    d.blocks = [Block(id="p000-b000", page=0, bbox=(0, 0, 1, 1), role="paragraph",
                      text="for every x ≤ 3 we have y", raw_lines=["for every x ≤ 3 we have y"],
                      line_ids=[], line_starts=[0], order=0,
                      font=FontSummary(name="f", size=10, bold=False, italic=False),
                      provenance=Provenance(source="text_layer"))]
    return d


def _props(root) -> None:
    d = root / SHA / "ocr-x"
    d.mkdir(parents=True)
    (d / "p0000.json").write_text(json.dumps({"model": "ocr-x", "revision": "r1", "page": 0,
        "elements": [{"cat": "text", "text": r"for every $x \le 3$ we have y"}]}))
    (d / "manifest.json").write_text(json.dumps(MAN))


def test_apply_document_and_cli(tmp_path):
    from paperparse.config import Config
    _props(tmp_path / "props")
    cfg = {"inline_math": {"source": "proposal", "proposal_model": "ocr-x",
                           "proposal_dir": str(tmp_path / "props")}}
    doc = apply_document(_doc(), Config.model_validate(cfg))
    assert [(a.start, a.end, a.latex) for a in doc.blocks[0].anns] == [(10, 15, r"x \le 3")]
    assert doc.pipeline.inline_math.n_latex == 1 and doc.pipeline.config_hash == "h"
    off = apply_document(_doc(), Config(inline_math={"source": "off"}))  # PKG-127: default on
    assert off == _doc()
    src = tmp_path / "in" / "sub" / "one"
    src.mkdir(parents=True)
    _doc().to_json(src / "document.json")
    (tmp_path / "in" / "sub" / "two").mkdir()
    (tmp_path / "in" / "sub" / "two" / "status.json").write_text('{"status": "x"}')
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    assert main(["--config", str(tmp_path / "c.yaml"), "--docs-root", str(tmp_path / "in"),
                 "--out-root", str(tmp_path / "out")]) == 0
    got = Document.from_json(tmp_path / "out" / "sub" / "one" / "document.json")
    assert got.pipeline.inline_math is not None and got.blocks[0].text == _doc().blocks[0].text
    assert (tmp_path / "out" / "sub" / "two" / "status.json").read_text() == '{"status": "x"}'



def test_apply_on_an_applied_document_reports_the_same_latex_count(tmp_path, capsys):
    # PKG-132 (review finding 4): a document that already carries inline LaTeX is left as is
    _props(tmp_path / "props")
    cfg = {"inline_math": {"source": "proposal", "proposal_model": "ocr-x",
                           "proposal_dir": str(tmp_path / "props")}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    src = tmp_path / "in" / "sub" / "one"
    src.mkdir(parents=True)
    _doc().to_json(src / "document.json")
    counts = []
    for step, (a, b) in enumerate([("in", "out1"), ("out1", "out2")]):
        assert main(["--config", str(tmp_path / "c.yaml"), "--docs-root", str(tmp_path / a),
                     "--out-root", str(tmp_path / b)]) == 0
        counts.append(json.loads(capsys.readouterr().out.strip().splitlines()[-1]))
    assert counts[0]["latex_strings"] == counts[1]["latex_strings"] == 1
    got = Document.from_json(tmp_path / "out2" / "sub" / "one" / "document.json")
    assert [(a.start, a.end, a.latex) for a in got.blocks[0].anns] == [(10, 15, r"x \le 3")]
    assert [d.code for d in got.diagnostics] == ["inline_math_overlay",
                                                 "inline_math_already_applied"]
