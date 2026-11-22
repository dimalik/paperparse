"""Guard: no paper- or venue-specific content in pipeline code or prompts (addendum §28.7–8).

``violations(root)`` scans the package directory ``root`` (``src/paperparse`` in the
repo; any directory in tests). Forbidden strings always come from the repo's
``bench/papers.yaml`` (every entry, any split, including the open probe fold ``dev2``);
gold fragments come from the repo's open splits (``dev``, ``dev2``):
``bench/gold/<paper_id>/gold.json``. Blind gold is never read.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import pytest
import yaml

from paperparse.textnorm import squash

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "paperparse"
PAPERS_YAML = REPO / "bench" / "papers.yaml"
GOLD_DIR = REPO / "bench" / "gold"

VENUE_CMP = re.compile(
    r"""(==|!=|\bin\b)\s*[\(\[]?\s*["'](acl|neurips|nips|icml|iclr|ieee|acm|lncs|emnlp|naacl|cvpr|arxiv)["']""",
    re.IGNORECASE)
MIN_FRAGMENT_WORDS = 8
OPEN_SPLITS = ("dev", "dev2")
MAX_FRAGMENTS_PER_PAPER = 200


def _collapse(s: str) -> str:
    return " ".join(s.casefold().split())


def _papers() -> list[dict]:
    data = yaml.safe_load(PAPERS_YAML.read_text(encoding="utf-8")) or {}
    return list(data.get("papers") or [])


@lru_cache(maxsize=1)
def forbidden_strings() -> frozenset[str]:
    out: set[str] = set()
    for p in _papers():
        pid = str(p.get("paper_id") or "")
        if pid:
            out.add(pid.casefold())
            m = re.match(r"[^0-9]*", pid)
            prefix = m.group(0) if m else ""
            if sum(ch.isalpha() for ch in prefix) >= 5:
                out.add(prefix.casefold())
        if p.get("arxiv_id"):
            out.add(str(p["arxiv_id"]).casefold())
        if p.get("expected_title"):
            out.add(_collapse(str(p["expected_title"])))
    out.discard("")
    return frozenset(out)


@lru_cache(maxsize=1)
def dev_gold_fragments() -> tuple[tuple[str, str], ...]:
    """(paper_id, squashed fragment) for gold fragments of >= 8 words, open splits only
    (dev and dev2; gold of the blind splits is never read)."""
    out: list[tuple[str, str]] = []
    for p in _papers():
        if p.get("split") not in OPEN_SPLITS:
            continue
        pid = str(p["paper_id"])
        gold = GOLD_DIR / pid / "gold.json"
        if not gold.is_file():
            continue
        data = json.loads(gold.read_text(encoding="utf-8"))
        n = 0
        for el in data.get("elements") or []:
            for frag in el.get("fragments") or []:
                if n >= MAX_FRAGMENTS_PER_PAPER:
                    break
                if len(frag.split()) >= MIN_FRAGMENT_WORDS and squash(frag):
                    out.append((pid, squash(frag)))
                    n += 1
            if n >= MAX_FRAGMENTS_PER_PAPER:
                break
    return tuple(out)


def _scanned_files(root: Path) -> list[Path]:
    bench = root / "bench"
    return sorted(f for f in root.rglob("*.py")
                  if bench not in f.parents and "__pycache__" not in f.parts)


def violations(root: Path) -> list[str]:
    """Every paper-/venue-specific finding in the ``*.py`` files under ``root``."""
    root = Path(root)
    forbidden = sorted(forbidden_strings())
    prompts_dir = root / "llm" / "prompts"
    fragments = None
    out: list[str] = []
    for f in _scanned_files(root):
        rel = f.relative_to(root).as_posix()
        raw = f.read_text(encoding="utf-8")
        text = _collapse(raw)
        for s in forbidden:
            if s in text:
                out.append(f"{rel}: contains paper-specific string {s!r}")
        for m in VENUE_CMP.finditer(raw):
            line = raw.count("\n", 0, m.start()) + 1
            out.append(f"{rel}:{line}: venue/style comparison {m.group(0)!r}")
        if f.parent == prompts_dir:
            if fragments is None:
                fragments = dev_gold_fragments()
            sq = squash(raw)
            for pid, frag in fragments:
                if frag in sq:
                    out.append(f"{rel}: contains a gold fragment of {pid}: {frag[:60]!r}")
    return out


# ------------------------------------------------------------------------- tests
def test_forbidden_strings_built_from_manifest():
    fs = forbidden_strings()
    papers = _papers()
    assert papers
    for p in papers:
        assert p["paper_id"].casefold() in fs
    assert "1706.03762" in fs
    assert "attention is all you need" in fs
    assert "vaswani" in fs  # paper_id prefix with >= 5 letters
    assert "chen" not in fs  # "chen2016-xgboost": prefix has < 5 letters


def test_repo_src_has_no_violations():
    assert violations(SRC) == []


def test_detects_venue_branch_and_arxiv_id(tmp_path):
    (tmp_path / "style.py").write_text('def f(style):\n    if style == "acl":\n        return 1\n',
                                       encoding="utf-8")
    sub = tmp_path / "stages"
    sub.mkdir()
    (sub / "ids.py").write_text('KNOWN = "1706.03762"\n', encoding="utf-8")
    found = violations(tmp_path)
    assert any(v.startswith("style.py:2: venue/style comparison") for v in found)
    assert any(v.startswith("stages/ids.py:") and "1706.03762" in v for v in found)
    assert len(found) == 2


def test_detects_titles_ids_and_membership_tests(tmp_path):
    (tmp_path / "a.py").write_text(
        'T = """Attention   is all\n  you NEED"""\n'
        'ok = venue in ("NeurIPS", "x")\n'
        "bad = venue in ['ICML']\n"
        'also = name != "ArXiv"\n', encoding="utf-8")
    found = violations(tmp_path)
    assert any("'attention is all you need'" in v for v in found)
    assert sum("venue/style comparison" in v for v in found) == 3
    assert {v.split(":")[1] for v in found if "venue/style" in v} == {"3", "4", "5"}


def test_bench_subtree_excluded(tmp_path):
    (tmp_path / "bench").mkdir()
    (tmp_path / "bench" / "x.py").write_text('ID = "vaswani2017-attention"\n', encoding="utf-8")
    (tmp_path / "notes.txt").write_text("vaswani2017-attention\n", encoding="utf-8")
    assert violations(tmp_path) == []


def test_prompt_with_gold_fragment_detected(tmp_path):
    frags = dev_gold_fragments()
    if not frags:
        pytest.skip("no dev-split gold.json files present")
    pid, frag = frags[0]
    # rebuild readable text from the gold element that produced the fragment
    data = json.loads((GOLD_DIR / pid / "gold.json").read_text(encoding="utf-8"))
    text = next(f for el in data["elements"] for f in el.get("fragments") or []
                if squash(f) == frag)
    prompts = tmp_path / "llm" / "prompts"
    prompts.mkdir(parents=True)
    (prompts / "p.py").write_text(f'EXAMPLE = """{text.upper()}"""\n', encoding="utf-8")
    (tmp_path / "other.py").write_text(f'EXAMPLE = """{text}"""\n', encoding="utf-8")
    found = [v for v in violations(tmp_path) if "gold fragment" in v]
    assert found and all(v.startswith("llm/prompts/p.py:") for v in found)


def _dev2() -> list[dict]:
    return [p for p in _papers() if p.get("split") == "dev2"]


@pytest.mark.skipif(not _dev2(), reason="no dev2 papers in the manifest")
def test_dev2_ids_titles_and_authors_are_forbidden():
    """PKG-20261117-57: dev2 content is benchmark content too (protocol v2 item 9)."""
    fs = forbidden_strings()
    for p in _dev2():
        pid = p["paper_id"].casefold()
        assert pid in fs and str(p["arxiv_id"]) in fs
        assert _collapse(p["expected_title"]) in fs
        surname = re.match(r"[^0-9]*", pid).group(0)
        if sum(ch.isalpha() for ch in surname) >= 5:
            assert surname in fs  # first-author name, as for the other splits


@pytest.mark.skipif(not _dev2(), reason="no dev2 papers in the manifest")
def test_dev2_title_and_author_in_code_detected(tmp_path):
    p = next(x for x in _dev2()
             if sum(ch.isalpha() for ch in re.match(r"[^0-9]*", x["paper_id"]).group(0)) >= 5)
    surname = re.match(r"[^0-9]*", p["paper_id"]).group(0)
    (tmp_path / "a.py").write_text(f'T = """{p["expected_title"].upper()}"""\n', encoding="utf-8")
    (tmp_path / "b.py").write_text(f'N = "{surname.capitalize()} et al."\n', encoding="utf-8")
    found = violations(tmp_path)
    assert any(v.startswith("a.py:") for v in found)
    assert any(v.startswith("b.py:") for v in found)


def test_dev2_gold_fragments_are_scanned():
    with_gold = [p["paper_id"] for p in _dev2()
                 if (GOLD_DIR / p["paper_id"] / "gold.json").is_file()]
    if not with_gold:
        pytest.skip("no dev2 gold.json files present")
    assert set(with_gold) <= {pid for pid, _ in dev_gold_fragments()}
