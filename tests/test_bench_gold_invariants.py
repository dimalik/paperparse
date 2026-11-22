"""Invariants of the generated dev tests (PKG-20261117-45), checked on the real dev data.

Only dev-split pairs are read (test / gen stay blind, addendum §27.1). Skipped when the
active set, the dev gold or the PDFs are absent (e.g. a fresh checkout without data).

* no `table_cell` parameter contains a TeX control sequence (H2);
* every `heading` test title is line-anchored in its PDF: one of its search strings
  ("N Title", "N. Title", "Title") begins a text line, optionally after a printed
  section-number token (H3).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from paperparse.bench.locate import PdfIndex
from paperparse.bench.manifest import DEFAULT_MANIFEST, PROJECT_ROOT, active_entries
from paperparse.bench.testgen import TEX_CONTROL, _heading_strings

GOLD = PROJECT_ROOT / "bench" / "gold"
PAPERS = PROJECT_ROOT / "papers"


def _dev_pairs() -> list[tuple[str, str, Path, Path]]:
    try:
        entries = active_entries(DEFAULT_MANIFEST)
    except (OSError, ValueError):
        return []
    out = []
    for e in entries:
        if e.split != "dev":
            continue
        for pdf_id in ("arxiv", "venue"):
            tests = GOLD / e.paper_id / f"tests.{pdf_id}.jsonl"
            pdf = PAPERS / e.paper_id / f"{pdf_id}.pdf"
            if tests.is_file() and pdf.is_file():
                out.append((e.paper_id, pdf_id, tests, pdf))
    return out


PAIRS = _dev_pairs()
pytestmark = pytest.mark.skipif(not PAIRS, reason="dev gold / PDFs not present")


def _load(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_no_tex_in_table_cell_params() -> None:
    bad = [(t["paper_id"], t["pdf_id"], t["id"], k)
           for _, _, tests, _ in PAIRS for t in _load(tests) if t["type"] == "table_cell"
           for k, v in t["params"].items() if isinstance(v, str) and TEX_CONTROL.search(v)]
    assert bad == []


@pytest.mark.parametrize("paper_id,pdf_id,tests,pdf", PAIRS,
                         ids=[f"{p}/{d}" for p, d, _, _ in PAIRS])
def test_heading_titles_line_anchored(paper_id: str, pdf_id: str, tests: Path,
                                      pdf: Path) -> None:
    from paperparse.pdf.extract import extract

    heads = [t for t in _load(tests) if t["type"] == "heading"]
    if not heads:
        return
    idx = PdfIndex(extract(pdf))
    bad = []
    for t in heads:
        p = t["params"]
        strings = _heading_strings(p.get("number"), p["title"])
        if not any(idx.starts_line(c, number_prefix=True)
                   for s in strings for c in idx.candidates(s)):
            bad.append((t["id"], p["title"]))
    assert bad == []
