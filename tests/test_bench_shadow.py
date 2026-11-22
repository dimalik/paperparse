"""PKG-20261119-107: the shadow split (fold C), a fifth, blind split that is never opened.

`shadow` behaves as `gen` in every code path: blind generation (no review files, no
overrides), generator crashes recorded as stage and exception class only, reports
restricted as for `gen` (`public_tag`), `--paper` refused. Its gold root is
`bench/gold_shadow/`. `gap` and `milestone-check` do not accept a shadow run. The repo's
existing splits are untouched by it."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from paperparse.bench import blind
from paperparse.bench.acquire import _reserve_group
from paperparse.bench.blind import (
    GOLD_GEN_ROOT, GOLD_ROOT, GOLD_SHADOW_ROOT, gold_root_for, is_blind, is_unattended,
    public_tag)
from paperparse.bench.cli import main as cli_main
from paperparse.bench.manifest import (
    BLIND_SPLITS, OPEN_SPLITS, SPLITS, UNATTENDED_SPLITS, PaperEntry, active_entries,
    load_manifest)
from paperparse.bench.report import gap, milestone_check
from paperparse.bench.runner import default_gold_root, run
from paperparse.bench.schema import load_tests

from test_bench_report import _res
from test_bench_runner import _active, _cli_roots, bench  # noqa: F401
from test_bench_testgen import _mini

REPO = Path(__file__).resolve().parents[1]


def test_split_constants_include_shadow() -> None:
    assert SPLITS == ("dev", "dev2", "test", "gen", "shadow")
    assert BLIND_SPLITS == ("test", "gen", "shadow")
    assert OPEN_SPLITS == ("dev", "dev2")
    assert UNATTENDED_SPLITS == ("gen", "shadow")


def test_manifest_accepts_shadow() -> None:
    e = PaperEntry(paper_id="x2026-y", arxiv_id="2611.00001", expected_title="t",
                   style="journal", columns=1, split="shadow", core=True)
    assert e.split == "shadow"


def test_shadow_is_blind_and_unattended_like_gen() -> None:
    assert is_blind("shadow") and is_unattended("shadow")
    assert is_unattended("gen") and not is_unattended("test") and not is_unattended("dev2")
    assert gold_root_for("shadow") == GOLD_SHADOW_ROOT == REPO / "bench" / "gold_shadow"
    assert gold_root_for("gen") == GOLD_GEN_ROOT and gold_root_for("test") == GOLD_ROOT
    assert default_gold_root("shadow") == Path("bench/gold_shadow")
    assert default_gold_root("gen") == Path("bench/gold_gen")
    for tag in ("style:acl", "two_column", "single_column", "cross_block", "body_only",
                "cross_column", "appendix", "split:shadow", "split:gen", "same_block"):
        assert public_tag("shadow", tag) == public_tag("gen", tag)
    assert not public_tag("shadow", "cross_column") and public_tag("test", "cross_column")


def test_shadow_has_its_own_reserve_pool() -> None:
    assert _reserve_group("shadow") == "shadow"
    assert len({_reserve_group(s) for s in ("dev", "gen", "dev2", "shadow")}) == 4


def test_runner_refuses_paper_for_shadow(bench, capsys) -> None:  # noqa: F811
    r = bench["roots"]
    _active(bench, [("synth", "shadow", None)])
    with pytest.raises(ValueError, match="blind"):
        run("pymupdf_raw", split="shadow", papers=["synth"], **r)
    args = ["run", "--system", "pymupdf_raw", "--split", "shadow", "--paper", "synth",
            *_cli_roots(bench), "--reports-root", str(r["reports_root"])]
    assert cli_main(args) == 2
    assert "not allowed" in capsys.readouterr().err
    assert not r["reports_root"].exists() or not any(r["reports_root"].iterdir())


def test_gap_and_milestone_check_reject_a_shadow_run(tmp_path, capsys) -> None:
    types = {"order": (70.0, 100)}
    dev = _res(tmp_path / "d", "dev", 80.0, types)
    tst = _res(tmp_path / "t", "test", 75.0, types)
    gen = _res(tmp_path / "g", "gen", 75.0, types)
    sh = _res(tmp_path / "s", "shadow", 75.0, types)
    with pytest.raises(ValueError, match="got split 'shadow'"):
        gap(dev, sh)
    with pytest.raises(ValueError, match="got split 'shadow'"):
        gap(dev, tst, sh)
    for k in range(6):
        runs = [dev, tst, gen, dev, tst, gen]
        runs[k] = sh
        with pytest.raises(ValueError, match="got split 'shadow'"):
            milestone_check(*runs)
    assert cli_main(["gap", str(dev), str(sh)]) == 2
    assert cli_main(["milestone-check", str(dev), str(tst), str(gen), str(dev), str(sh),
                     str(gen)]) == 2
    assert "shadow" in capsys.readouterr().err


def test_shadow_build_into_gold_shadow_with_status(synth_two_col, tmp_path, capsys) -> None:
    from paperparse.bench.testgen import main

    path, spec = synth_two_col
    man, papers = _mini(tmp_path, spec, path, [
        ("s1", "shadow", True, "gold_shadow"), ("s2", "shadow", True, "gold_shadow"),
        ("g1", "gen", True, "gold_gen")])
    gs = tmp_path / "gold_shadow"
    blind.record_generator_error(gs / "s2", "gold_html", KeyError("x"))
    (gs / "s2" / "tests.arxiv.jsonl").write_text("stale\n")
    assert main(["--paper", "s1", "--paper", "s2", "--manifest", str(man), "--papers-root",
                 str(papers), "--gold-root", str(gs)]) == 0
    out = capsys.readouterr().out
    assert "s2/arxiv: skipped (generator error: gold_html)" in out
    assert "shadow status written to" in out
    # blind and unattended: no review notes, no overrides
    files = sorted(p.relative_to(gs / "s1").as_posix() for p in (gs / "s1").rglob("*"))
    assert files == ["alignment.arxiv.json", "gold.json", "tests.arxiv.jsonl"]
    assert not list(tmp_path.rglob("overrides.yaml"))
    assert not (gs / "s2" / "tests.arxiv.jsonl").exists()
    assert all("split:shadow" in t.tags for t in load_tests(gs / "s1" / "tests.arxiv.jsonl"))
    status = (gs / "STATUS.md").read_text()
    assert status.startswith("# Shadow fold (fold C) gold set status")
    rows = [ln for ln in status.splitlines() if ln.startswith("| s")]
    assert [r.split("|")[1].strip() for r in rows] == ["s1", "s2"]  # shadow papers only
    assert rows[1].endswith("| no | 0 | gold_html: KeyError |")


def test_shadow_overrides_ignored(synth_two_col, tmp_path) -> None:
    """As for gen: an overrides.yaml in a shadow gold dir is never applied."""
    from paperparse.bench.testgen import main

    path, spec = synth_two_col
    man, papers = _mini(tmp_path, spec, path, [("s1", "shadow", True, "gold_shadow")])
    gs = tmp_path / "gold_shadow"
    main(["--paper", "s1", "--manifest", str(man), "--papers-root", str(papers),
          "--gold-root", str(gs)])
    ref = (gs / "s1" / "tests.arxiv.jsonl").read_bytes()
    some = load_tests(gs / "s1" / "tests.arxiv.jsonl")[0].id
    (gs / "s1" / "overrides.yaml").write_text(yaml.safe_dump({"drop": [some]}))
    main(["--paper", "s1", "--manifest", str(man), "--papers-root", str(papers),
          "--gold-root", str(gs)])
    assert (gs / "s1" / "tests.arxiv.jsonl").read_bytes() == ref


def test_testgen_crash_on_shadow_paper_recorded_class_only(synth_two_col, tmp_path, capsys,
                                                            monkeypatch) -> None:
    from paperparse.bench import testgen

    path, spec = synth_two_col
    man, papers = _mini(tmp_path, spec, path, [("s1", "shadow", True, "gold_shadow")])

    def boom(*a, **kw):
        raise ValueError("secret paper text")

    monkeypatch.setattr(testgen, "run_one", boom)
    gs = tmp_path / "gold_shadow"
    assert testgen.main(["--paper", "s1", "--manifest", str(man), "--papers-root",
                         str(papers), "--gold-root", str(gs)]) == 1
    out = capsys.readouterr().out
    assert "s1/arxiv: ERROR ValueError" in out and "secret" not in out
    assert blind.generator_errors(gs / "s1") == {"testgen:arxiv": "ValueError"}


@pytest.mark.parametrize("module, fn", [("gold_html", "build_one"), ("gold_bbl", "enrich_one")])
def test_gold_generator_failure_on_shadow_paper_prints_class_only(
        tmp_path, capsys, monkeypatch, module, fn) -> None:
    import importlib

    mod = importlib.import_module(f"paperparse.bench.{module}")
    man = tmp_path / "papers.yaml"
    man.write_text(yaml.safe_dump({"papers": [{
        "paper_id": "s1", "arxiv_id": "2601.00001", "expected_title": "T", "style": "journal",
        "columns": 1, "split": "shadow", "core": True}]}))

    def boom(*a, **kw):
        raise RuntimeError("secret paper text")

    monkeypatch.setattr(mod, fn, boom)
    assert mod.main(["--paper", "s1", "--manifest", str(man), "--gold-root",
                     str(tmp_path / "gs")]) == 1
    out = capsys.readouterr().out
    assert "s1: FAILED (RuntimeError)" in out and "secret" not in out
    assert blind.generator_errors(tmp_path / "gs" / "s1") == {module: "RuntimeError"}


# ---------------------------------------------------------------- the repo's fold C

def test_repo_shadow_fold() -> None:
    """Fold C in the repo: core papers of split shadow, active as shadow, disjoint from
    every other split (ids, arXiv ids, titles). Only ids of colliding entries are printed."""
    m = load_manifest(REPO / "bench" / "papers.yaml")
    shadow = [p for p in m.papers if p.split == "shadow"]
    assert len(shadow) == SHADOW_PAPERS
    assert all(p.core for p in shadow)
    other = [p for p in m.papers if p.split != "shadow"]
    keys = {k for p in other for k in (p.paper_id, p.arxiv_id, p.expected_title.casefold())}
    bad = [p.paper_id for p in shadow
           if {p.paper_id, p.arxiv_id, p.expected_title.casefold()} & keys]
    assert not bad
    act = [e for e in active_entries(REPO / "bench" / "papers.yaml",
                                     REPO / "bench" / "active.yaml") if e.split == "shadow"]
    assert sorted(e.paper_id for e in act) == sorted(p.paper_id for p in shadow)
    assert all(e.substituted_for is None for e in act)


SHADOW_PAPERS = 12  # PKG-20261119-107 phase B
