"""PKG-20261117-57: the open probe fold `dev2` (protocol v2 fold B).

`dev2` is accepted everywhere a split is named and is reported exactly like `dev`;
`--split dev` keeps selecting the papers it selected before `dev2` existed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from paperparse.bench.blind import GOLD_ROOT, gold_root_for, is_blind, public_tag
from paperparse.bench.cli import main as cli_main
from paperparse.bench.manifest import (
    BLIND_SPLITS, OPEN_SPLITS, SPLITS, PaperEntry, active_entries, load_manifest)
from paperparse.bench.report import load_results
from paperparse.bench.runner import default_gold_root, run, select_pairs

from test_bench_runner import _active, _cli_roots, _files, bench  # noqa: F401

REPO = Path(__file__).resolve().parents[1]

# The dev split as it was before dev2 existed (PKG-20261117-57): 12 active papers.
DEV_PAPERS = [
    "vaswani2017-attention", "devlin2019-bert", "peters2018-elmo", "reimers2019-sbert",
    "strubell2019-energy", "he2016-resnet", "ioffe2015-batchnorm", "finn2017-maml",
    "chen2020-simclr", "chen2016-xgboost", "dosovitskiy2021-vit", "kingma2014-vae"]


def test_split_constants() -> None:
    assert SPLITS == ("dev", "dev2", "test", "gen", "shadow")  # PKG-107: + shadow (fold C)
    assert OPEN_SPLITS == ("dev", "dev2") and BLIND_SPLITS == ("test", "gen", "shadow")


def test_dev2_is_not_blind() -> None:
    assert is_blind("dev2") is False
    assert is_blind("dev") is False and is_blind("test") and is_blind("gen")
    assert public_tag("dev2", "cross_column") and public_tag("dev2", "appendix")
    assert gold_root_for("dev2") == GOLD_ROOT
    assert default_gold_root("dev2") == Path("bench/gold")


def test_manifest_accepts_dev2() -> None:
    e = PaperEntry(paper_id="x2026-y", arxiv_id="2611.00001", expected_title="t",
                   style="revtex", columns=2, split="dev2", core=True)
    assert e.split == "dev2"


def test_dev2_run_writes_the_same_artifacts_as_dev(bench) -> None:  # noqa: F811
    roots = bench["roots"]
    dev = run("pymupdf_raw", split="dev", run_id="a-dev", **roots)
    _active(bench, [("synth", "dev2", None), ("synth2", "dev2", None)])
    dev2 = run("pymupdf_raw", split="dev2", run_id="a-dev2", **roots)
    assert _files(dev2) == _files(dev)
    assert "synth/arxiv/document.json" in _files(dev2)
    assert "synth/arxiv/failures.md" in _files(dev2)
    a, b = load_results(dev), load_results(dev2)
    assert set(a) == set(b) and "results" in b and "blind" not in b
    assert len(b["results"]) == len(a["results"]) == 16
    assert set(b["run_meta"]["pairs"]) == {"synth/arxiv", "synth2/arxiv"}
    assert b["run_meta"]["split"] == "dev2"
    assert [r["passed"] for r in b["results"]] == [r["passed"] for r in a["results"]]
    md = (dev2 / "summary.md").read_text()
    assert "## Pass rate by paper" in md and "no milestone yet" in md


def test_dev_and_dev2_select_disjoint_papers(bench) -> None:  # noqa: F811
    roots = bench["roots"]
    _active(bench, [("synth", "dev", None), ("synth2", "dev2", None)])
    d = load_results(run("pymupdf_raw", split="dev", run_id="d", **roots))
    d2 = load_results(run("pymupdf_raw", split="dev2", run_id="d2", **roots))
    assert set(d["run_meta"]["pairs"]) == {"synth/arxiv"}
    assert set(d2["run_meta"]["pairs"]) == {"synth2/arxiv"}
    with pytest.raises(ValueError, match="not in the active dev2 split"):
        run("pymupdf_raw", split="dev2", papers=["synth"], run_id="x", **roots)


def test_cli_accepts_dev2_and_paper(bench, capsys) -> None:  # noqa: F811
    _active(bench, [("synth", "dev2", None), ("synth2", "dev", None)])
    r = bench["roots"]
    args = ["run", "--system", "pymupdf_raw", "--split", "dev2", "--paper", "synth",
            "--run-id", "c2", *_cli_roots(bench), "--reports-root", str(r["reports_root"])]
    assert cli_main(args) == 0
    out = capsys.readouterr().out
    assert "1 pairs" in out and "blind" not in out
    assert (r["reports_root"] / "c2" / "synth" / "arxiv" / "document.json").is_file()
    assert cli_main(["status", *_cli_roots(bench)]) == 0
    assert "| synth | dev2 | arxiv |" in capsys.readouterr().out
    assert cli_main(["compare", str(r["reports_root"] / "c2"),
                     str(r["reports_root"] / "c2")]) == 0


@pytest.mark.skipif(not (REPO / "bench" / "active.yaml").is_file(), reason="no active set")
def test_repo_dev_split_selects_the_same_papers_as_before_dev2() -> None:
    manifest, active = REPO / "bench" / "papers.yaml", REPO / "bench" / "active.yaml"
    dev = [e.paper_id for e in active_entries(manifest, active) if e.split == "dev"]
    assert dev == DEV_PAPERS
    pairs = select_pairs(split="dev", papers=None, pdf_ids=("arxiv", "venue"),
                         gold_root=REPO / "bench" / "gold", papers_root=REPO / "papers",
                         manifest_path=manifest, active_path=active)
    if pairs:  # PDFs and tests are present in a full checkout
        assert sorted({p for p, _ in pairs}) == sorted(DEV_PAPERS)


@pytest.mark.skipif(not (REPO / "bench" / "active.yaml").is_file(), reason="no active set")
def test_repo_dev2_is_disjoint_from_every_other_split() -> None:
    """dev2 shares no paper id, arXiv id or title with dev, test or gen (any entry,
    reserves included). Only ids of colliding dev2 entries are printed."""
    from paperparse.bench.acquire import squash

    papers = load_manifest(REPO / "bench" / "papers.yaml").papers
    dev2 = [p for p in papers if p.split == "dev2"]
    other = [p for p in papers if p.split != "dev2"]
    ids = {p.arxiv_id for p in other}
    titles = {squash(p.expected_title) for p in other}
    bad = [p.paper_id for p in dev2
           if p.arxiv_id in ids or squash(p.expected_title) in titles
           or any(t and (t in squash(p.expected_title) or squash(p.expected_title) in t)
                  for t in titles)]
    assert bad == []
    active = [e for e in active_entries(REPO / "bench" / "papers.yaml",
                                        REPO / "bench" / "active.yaml") if e.split == "dev2"]
    assert all(e.substituted_for is None or e.substituted_for in {p.paper_id for p in dev2}
               for e in active)


def test_report_open_splits_get_the_gap_block(tmp_path) -> None:
    from paperparse.bench.report import write_report

    for split in ("dev", "dev2"):
        d = write_report(tmp_path / split, [], [], run_meta={"split": split})
        assert "no milestone yet" in (d / "summary.md").read_text()
        assert "results" in json.loads((d / "results.json").read_text())
