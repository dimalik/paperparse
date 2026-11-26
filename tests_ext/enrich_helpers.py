"""Fixtures for the enrich tests: the corpus helper's document plus a results table with ``html``
(two-row header, row/col spans, a bold cell) and paragraphs that mention tables; temporary corpora."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from corpus_helpers import make_doc, write_parse_dir

from paperparse_ext.corpus.bundle import add_paper, bundle_dirs, file_sha256

SHA_A = "a1" * 32
SHA_B = "b2" * 32
SHA_C = "c3" * 32
PID_A, PID_B, PID_C = SHA_A[:16], SHA_B[:16], SHA_C[:16]
RESULTS = "p001-b012"
HELPER_TABLE = "p001-b008"
RESULTS_HTML = (
    "<table><tr><th rowspan=\"2\">System</th><th colspan=\"2\">Dev</th><th colspan=\"2\">Test</th></tr>"
    "<tr><th>P</th><th>F0.5</th><th>P</th><th>F0.5</th></tr>"
    "<tr><td>Baseline</td><td>50.1</td><td>48.0</td><td>51.3</td><td>49.9</td></tr>"
    "<tr><td>Ours</td><td><b>61.2</b></td><td>60.4</td><td>62.0</td><td>1,234.5</td></tr></table>")
# the grid table_grid gives for RESULTS_HTML (span copies are '') = tables.grid(raw=True)
RESULTS_GRID_RAW = [["System", "Dev", "", "Test", ""], ["", "P", "F0.5", "P", "F0.5"],
                    ["Baseline", "50.1", "48.0", "51.3", "49.9"], ["Ours", "**61.2**", "60.4", "62.0", "1,234.5"]]
# tables.grid: in header rows a colspan header fills every column it covers
RESULTS_GRID = [["System", "Dev", "Dev", "Test", "Test"]] + RESULTS_GRID_RAW[1:]
PARA_T2 = "As Table 2 shows, Ours reaches 61.2 F0.5 on the Italian WidgetSet test set."
PARA_DASH = "The score rose from 50.1 to 61.2 – a gain of 11.1 points on grammatical error correction."
PARA_T1 = "Table 1 lists the widgets we measured."
PARA_T10 = "Table 10 in the appendix lists more widgets."


def make_enrich_doc(sha: str = SHA_A) -> dict:
    d = make_doc()
    d["source"]["sha256"] = sha
    blocks = d["blocks"]
    at = next(i for i, b in enumerate(blocks) if b["id"] == "p001-b010") + 1

    def blk(bid, role, md, **extra):
        b = {"id": bid, "page": 1, "bbox": [10.0, 300.0, 200.0, 320.0], "label": role, "role": role, "order": 0,
             "text": md, "md": md, "html": "", "flags": []}
        b.update(extra)
        return b

    new = [blk("p001-b011", "table_caption", "Table 2: Results on WidgetSet (Italian)."),
           blk(RESULTS, "table_body", "| System | Dev | Test |\n|---|---|---|\n| Ours | 61.2 | 62.0 |",
               html=RESULTS_HTML, caption_id="p001-b011"),
           blk("p001-b013", "paragraph", PARA_T2),
           blk("p001-b014", "paragraph", PARA_DASH),
           blk("p001-b015", "paragraph", PARA_T1),
           blk("p001-b016", "paragraph", PARA_T10)]
    blocks[at:at] = new
    n = 0
    for b in blocks:
        if b["order"] is not None:
            b["order"] = n
            n += 1
    t = new[1]
    d["tables"].append({"id": t["id"], "page": t["page"], "bbox": t["bbox"], "caption_id": t["caption_id"],
                        "md": t["md"], "html": t["html"]})
    return d


def make_corpus(tmp_path: Path, shas=(SHA_A,)) -> Path:
    corpus = tmp_path / "corpus"
    for i, sha in enumerate(shas):
        src = write_parse_dir(tmp_path / f"parse{i}", doc=make_enrich_doc(sha))
        add_paper(corpus, src)
    return corpus


def manifest_ok(corpus: Path) -> bool:
    """Every bundle file still matches its manifest hash."""
    for b in bundle_dirs(corpus):
        man = json.loads((b / "manifest.json").read_text(encoding="utf-8"))
        for rel, info in man["files"].items():
            if file_sha256(b / rel) != info["sha256"]:
                return False
    return True


def example_record(pid: str = PID_A, *, model: str = "hosted:openrouter:test/model-a") -> dict:
    """The package's example record with the fixture's ids: every item grounded."""
    return copy.deepcopy({
        "schema": "paperparse-enrich/1", "paper_id": pid,
        "profile": {"prompt": "enrich/v1", "prompt_sha256": "0" * 64, "model": model, "params": {}},
        "created": "2026-11-26T12:00:00Z", "usage": {"tokens_in": 100, "tokens_out": 20, "cost_usd": 0.01},
        "summary": {"tldr": {"text": "Widgets.", "evidence": [{"id": "b:p000-b003", "quote": "We study ABSTRACTWORD widgets."}]},
                    "problem": {"text": "Widgets matter.", "evidence": []}},
        "keywords": [{"term": "grammatical error correction"}, {"term": "GEC"}],
        "meta": {"tasks": [{"name": "grammatical error correction",
                            "evidence": [{"id": "b:p001-b014", "quote": "on grammatical error correction"}]}],
                 "datasets": [{"name": "WidgetSet", "evidence": [{"id": "t:" + RESULTS, "quote": "Results on WidgetSet"}]}],
                 "methods": [], "metrics": [{"name": "F0.5", "evidence": [{"id": "b:p001-b013", "quote": "61.2 F0.5"}]}],
                 "model_families": [], "contributions": [], "limitations": [],
                 "languages": [{"name": "Italian", "code": "it", "evidence": [{"id": "b:p001-b013", "quote": "the Italian WidgetSet"}]}],
                 "paper_type": "system", "code_urls": ["https://example.org/code"]},
        "facts": [{"task": "grammatical error correction", "dataset": "WidgetSet", "language": "it", "metric": "F0.5",
                   "value": "61.2", "unit": None, "split": "dev", "system": "Ours", "setting": None, "is_own": True,
                   "locator": {"object_id": RESULTS, "row": 3, "col": 1, "row_header": "Ours", "col_header": "Dev"},
                   "quote": "Ours | **61.2**"}]})
