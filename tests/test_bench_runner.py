"""Unit tests for paperparse.bench.runner and the paperparse-bench CLI (miniature benchmark)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from paperparse.bench import baselines
from paperparse.bench.cli import main as cli_main
from paperparse.bench.report import load_results
from paperparse.bench.runner import run
from paperparse.bench.schema import BenchTest, dump_tests
from paperparse.config import Config
from paperparse.llm import FakeLLM
from paperparse.model import Document
from paperparse.render_md import render_markdown


def _entry(pid: str, arxiv_id: str) -> dict:
    return {"paper_id": pid, "arxiv_id": arxiv_id, "expected_title": "Synthetic",
            "style": "neurips", "columns": 2, "split": "dev", "tags": [], "core": True}


def _tests(spec, pid: str, pdf_id: str = "arxiv") -> list[BenchTest]:
    tags = ["split:dev"]
    mk = lambda typ, params, **kw: BenchTest.make(  # noqa: E731
        typ, params, paper_id=pid, pdf_id=pdf_id, tags=kw.pop("tags", tags), **kw)
    before, after = spec.cross_column_pairs[0]
    return [
        mk("text_present", {"text": spec.title}, page=0),
        mk("text_present", {"text": spec.flow[4][:80]}, page=0),
        mk("text_present", {"text": "this sentence is nowhere in the synthetic paper"}),
        mk("text_absent", {"text": spec.furniture[0]}),
        mk("order", {"before": before, "after": after}, page=0,
           tags=tags + ["cross_column"]),
        mk("heading", {"title": "Introduction", "level": 1, "number": "1"}),
        mk("table_shape", {"label": "Table 1", "n_rows": 4, "n_cols": 3}, page=1),
        mk("ref_count", {"n": 3}),
    ]


@pytest.fixture
def bench(tmp_path: Path, synth_two_col) -> dict:
    """Miniature benchmark: synth (arxiv) and synth2 (arxiv) with tests; gold for synth."""
    path, spec = synth_two_col
    papers, gold = tmp_path / "papers", tmp_path / "gold"
    for pid in ("synth", "synth2"):
        (papers / pid).mkdir(parents=True)
        shutil.copy(path, papers / pid / "arxiv.pdf")
        dump_tests(_tests(spec, pid), gold / pid / "tests.arxiv.jsonl")
    (papers / "synth" / "venue.pdf").write_bytes(path.read_bytes())  # no tests -> skipped
    gold_doc = {"paper_id": "synth", "arxiv_id": "2601.00001", "html_source_url": "x",
                "title": spec.title, "authors": [], "elements": [], "tables": [],
                "figures": [], "footnotes": [], "equations": [], "references": [],
                "citations": [], "urls": [], "conversion_errors": 0}
    (gold / "synth" / "gold.json").write_text(json.dumps(gold_doc), encoding="utf-8")
    (gold / "synth" / "alignment.arxiv.json").write_text(
        json.dumps({"coverage": 0.8, "coverage_body": 0.9, "coverage_appendix": 0.2,
                    "fragments": {}}), encoding="utf-8")
    manifest = tmp_path / "papers.yaml"
    manifest.write_text(yaml.safe_dump({"papers": [_entry("synth", "2601.00001"),
                                                   _entry("synth2", "2601.00002")]}))
    roots = dict(gold_root=gold, papers_root=papers, reports_root=tmp_path / "reports",
                 manifest_path=manifest)
    return {"roots": roots, "spec": spec, "tmp": tmp_path}


def test_run_rules_writes_artifacts(bench) -> None:
    run_dir = run("paperparse_rules", papers=["synth"], run_id="r1", **bench["roots"])
    assert run_dir == bench["roots"]["reports_root"] / "r1"
    assert (run_dir / "results.json").is_file() and (run_dir / "summary.md").is_file()
    pair = run_dir / "synth" / "arxiv"
    assert (pair / "failures.md").is_file()
    doc = Document.from_json(pair / "document.json")
    assert len(doc.pages) == 2
    assert not (run_dir / "synth" / "venue").exists()
    data = load_results(run_dir)
    assert len(data["results"]) == 8
    meta = data["run_meta"]
    assert meta["system"] == "paperparse_rules" and meta["partial"] is False
    assert meta["config_hash"] and meta["config"]["use_llm"] is True
    assert meta["pairs"]["synth/arxiv"]["status"] == "ok"
    assert meta["pairs"]["synth/arxiv"]["wall_secs"] >= 0
    assert meta["started"] <= meta["ended"]
    m = data["metrics"]["synth/arxiv"]
    assert m["wall_secs"] == meta["pairs"]["synth/arxiv"]["wall_secs"]
    # gold.json (0 references) was used: the error is the predicted reference count
    assert m["ref_count_err"] == len(doc.references) and m["llm_calls"] == 0
    res = data["results"]
    assert sorted(r["passed"] for r in res if r["type"] == "text_present") == [
        False, True, True]
    order = next(r for r in res if r["type"] == "order")
    assert order["passed"] is True and "cross_column" in order["tags"]
    assert all(r["paper_id"] == "synth" and r["pdf_id"] == "arxiv" for r in res)


def test_failures_md_content(bench) -> None:
    run_dir = run("pymupdf_raw", papers=["synth"], run_id="r2", **bench["roots"])
    text = (run_dir / "synth" / "arxiv" / "failures.md").read_text(encoding="utf-8")
    data = load_results(run_dir)
    failed = [r for r in data["results"] if r["passed"] is False]
    assert failed
    for r in failed:
        assert f"## {r['id']} · {r['type']}" in text
    # The missing sentence has no match; the heading test (no sections) shows context.
    absent = next(r for r in failed if r["type"] == "text_present")
    sect = text.split(f"## {absent['id']}")[1].split("\n## ")[0]
    assert "predicted: no match" in sect
    head = next(r for r in failed if r["type"] == "heading")
    sect = text.split(f"## {head['id']}")[1].split("\n## ")[0]
    assert "predicted: «" in sect and "Introduction" in sect
    ctx = sect.split("«")[1].split("»")[0]
    assert len(ctx) <= 200


def test_split_selection_and_default_run_id(bench) -> None:
    run_dir = run("pymupdf_raw", split="dev", **bench["roots"])
    assert run_dir.name.startswith("pymupdf_raw-")
    data = load_results(run_dir)
    assert set(data["run_meta"]["pairs"]) == {"synth/arxiv", "synth2/arxiv"}
    run_dir = run("pymupdf_raw", split="test", run_id="none", **bench["roots"])
    meta = load_results(run_dir)["run_meta"]
    assert meta["n_pairs"] == 0 and "pairs" not in meta


def test_crash_is_recorded_and_run_continues(bench, monkeypatch) -> None:
    def flaky(pdf, config, llm):
        if "synth2" in str(pdf):
            raise RuntimeError("boom")
        return baselines.baseline_pymupdf_raw(pdf)

    monkeypatch.setitem(baselines.SYSTEMS, "pymupdf_raw", flaky)
    run_dir = run("pymupdf_raw", run_id="crash", **bench["roots"])
    data = load_results(run_dir)
    meta = data["run_meta"]
    assert meta["pairs"]["synth2/arxiv"]["status"] == "crash"
    assert "boom" in meta["pairs"]["synth2/arxiv"]["error"]
    assert meta["crashes"] == [{"pair": "synth2/arxiv", "error": "RuntimeError: boom"}]
    assert meta["pairs"]["synth/arxiv"]["status"] == "ok"
    crashed = [r for r in data["results"] if r["paper_id"] == "synth2"]
    assert len(crashed) == 8 and all(r["passed"] is False for r in crashed)
    assert "synth2/arxiv" not in data["metrics"]
    assert (run_dir / "summary.md").is_file()
    fm = (run_dir / "synth2" / "arxiv" / "failures.md").read_text(encoding="utf-8")
    assert "crashed" in fm and "RuntimeError: boom" in fm
    assert not (run_dir / "synth2" / "arxiv" / "document.json").exists()


def test_max_pages_partial(bench) -> None:
    run_dir = run("pymupdf_raw", papers=["synth"], run_id="mp", max_pages=1, **bench["roots"])
    meta = load_results(run_dir)["run_meta"]
    assert meta["partial"] is True and meta["max_pages"] == 1
    doc = Document.from_json(run_dir / "synth" / "arxiv" / "document.json")
    assert len(doc.pages) == 1 and doc.source.n_pages == 1
    assert (run_dir / "synth" / "arxiv" / "input.first1.pdf").is_file()
    assert meta["pairs"]["synth/arxiv"]["n_pages"] == 1


def test_vlm_markdown_with_fake_llm(bench) -> None:
    spec = bench["spec"]
    md = {0: f"# {spec.title}\n\n## 1 Introduction\n\nSome *text*.",
          1: "Table 1: Synthetic results.\n\n| Model | BLEU | Params |\n|---|---|---|\n"
             "| Base | 27.3 | 65M |\n| Big | 28.4 | 213M |\n| Ours | 29.1 | 70M |"}
    seen: list[int] = []

    def responder(messages, **kw):
        seen.append(len(seen))
        return md[(len(seen) - 1) % 2]

    llm = FakeLLM(responder)
    run_dir = run("vlm_markdown", papers=["synth"], run_id="vlm", llm=llm, **bench["roots"])
    data = load_results(run_dir)
    assert len(llm.calls) == 2
    res = {r["type"]: r["passed"] for r in data["results"]}
    assert res["table_shape"] is True
    meta = data["run_meta"]
    assert meta["prompt_versions"] == {"baseline_vlm_markdown": "baseline_vlm_markdown/v1"}
    assert meta["pairs"]["synth/arxiv"]["llm_stats"]["baseline_vlm_markdown"]["calls"] == 2
    assert data["metrics"]["synth/arxiv"]["llm_calls"] == 2


def test_unknown_system_and_paper(bench) -> None:
    with pytest.raises(KeyError):
        run("nope", **bench["roots"])
    with pytest.raises(KeyError):
        run("pymupdf_raw", papers=["missing"], **bench["roots"])


def _cli_roots(bench) -> list[str]:
    r = bench["roots"]
    return ["--gold-root", str(r["gold_root"]), "--papers-root", str(r["papers_root"]),
            "--manifest", str(r["manifest_path"])]


def test_cli_run_and_compare(bench, capsys) -> None:
    r = bench["roots"]
    base = _cli_roots(bench) + ["--reports-root", str(r["reports_root"])]
    assert cli_main(["run", "--system", "pymupdf_raw", "--run-id", "A", "--paper", "synth",
                     "--pdf", "arxiv", *base]) == 0
    assert cli_main(["run", "--system", "paperparse_rules", "--run-id", "B",
                     "--paper", "synth", "--cache-mode", "off", *base]) == 0
    capsys.readouterr()
    assert load_results(r["reports_root"] / "B")["run_meta"]["config"]["llm"][
        "cache_mode"] == "off"
    assert cli_main(["compare", str(r["reports_root"] / "A"), "B",
                     "--reports-root", str(r["reports_root"])]) == 0
    out = capsys.readouterr().out
    assert "## By type" in out and "| text_present |" in out and "| order |" in out
    assert "## By tag" in out and "cross_column" in out


def test_cli_status(bench, capsys) -> None:
    assert cli_main(["status", *_cli_roots(bench)]) == 0
    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if ln.startswith("| synth")]
    assert len(lines) == 4  # 2 papers x 2 pdfs
    row = next(ln for ln in lines if ln.startswith("| synth | dev | arxiv"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    # usable on coverage_body (0.9) although coverage (0.8) is below 0.85; body_only
    assert cells == ["synth", "dev", "arxiv", "yes", "yes", "0.800", "0.900", "0.200", "8",
                     "yes", "yes"]
    row = next(ln for ln in lines if ln.startswith("| synth2 | dev | arxiv"))
    assert [c.strip() for c in row.strip("|").split("|")][3:] == [
        "yes", "no", "—", "—", "—", "8", "no", "no"]
    assert "1 usable pairs (coverage_body >= 0.85)" in out


# ---------------------------------------------------------------- PKG-20261116-39

def test_existing_run_id_rejected_without_overwrite(bench, capsys) -> None:
    run_dir = run("pymupdf_raw", papers=["synth"], run_id="dup", **bench["roots"])
    stale = run_dir / "stale.txt"
    stale.write_text("x")
    with pytest.raises(FileExistsError):
        run("pymupdf_raw", papers=["synth"], run_id="dup", **bench["roots"])
    r = bench["roots"]
    args = ["run", "--system", "pymupdf_raw", "--run-id", "dup", "--paper", "synth",
            *_cli_roots(bench), "--reports-root", str(r["reports_root"])]
    assert cli_main(args) == 2
    assert "already exists" in capsys.readouterr().err
    assert stale.exists()
    assert cli_main([*args, "--overwrite"]) == 0
    assert not stale.exists() and (run_dir / "results.json").is_file()


def test_corrupt_gold_is_input_error_and_run_completes(bench) -> None:
    gold = bench["roots"]["gold_root"] / "synth" / "gold.json"
    gold.write_text("{not json", encoding="utf-8")
    run_dir = run("pymupdf_raw", run_id="corrupt", **bench["roots"])
    data = load_results(run_dir)
    meta = data["run_meta"]
    assert meta["pairs"]["synth/arxiv"]["status"] == "input_error"
    assert meta["pairs"]["synth2/arxiv"]["status"] == "ok"
    assert meta["pair_errors"][0]["pair"] == "synth/arxiv"
    assert {r["paper_id"] for r in data["results"]} == {"synth2"}  # not scored, not failed
    md = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "## Pairs not scored normally" in md and "input_error" in md


def test_scoring_error_is_recorded(bench, monkeypatch) -> None:
    from paperparse.bench import runner as runner_mod

    def boom(*a, **kw):
        raise RuntimeError("metrics broke")

    monkeypatch.setattr(runner_mod, "document_metrics", boom)
    run_dir = run("pymupdf_raw", papers=["synth"], run_id="serr", **bench["roots"])
    meta = load_results(run_dir)["run_meta"]
    assert meta["pairs"]["synth/arxiv"]["status"] == "scoring_error"
    assert "metrics broke" in meta["pairs"]["synth/arxiv"]["error"]
    assert (run_dir / "summary.md").is_file()


# ---------------------------------------------------------------- PKG-20261116-33

def _active(bench, entries: list[tuple[str, str, str | None]]) -> None:
    """Write active.yaml next to the miniature manifest."""
    (bench["tmp"] / "active.yaml").write_text(yaml.safe_dump({"papers": [
        {"paper_id": p, "split": s, "substituted_for": f} for p, s, f in entries]}))


def _manifest_with_reserve(bench) -> None:
    """synth (dev core), synth2 (test core, unusable) and res (reserve, split dev in the
    manifest) that replaced synth2 and so inherits split test."""
    spec, tmp = bench["spec"], bench["tmp"]
    papers, gold = bench["roots"]["papers_root"], bench["roots"]["gold_root"]
    (papers / "res").mkdir()
    shutil.copy(papers / "synth" / "arxiv.pdf", papers / "res" / "arxiv.pdf")
    dump_tests(_tests(spec, "res"), gold / "res" / "tests.arxiv.jsonl")
    e2 = _entry("synth2", "2601.00002")
    e2["split"] = "test"
    res = _entry("res", "2601.00003")
    res["core"] = False
    (tmp / "papers.yaml").write_text(yaml.safe_dump(
        {"papers": [_entry("synth", "2601.00001"), e2, res]}))
    _active(bench, [("synth", "dev", None), ("res", "test", "synth2")])


def _files(d: Path) -> list[str]:
    return sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())


def test_reserve_replacing_test_paper_is_treated_as_test(bench) -> None:
    _manifest_with_reserve(bench)
    dev = load_results(run("pymupdf_raw", split="dev", run_id="d", **bench["roots"]))
    assert set(dev["run_meta"]["pairs"]) == {"synth/arxiv"}  # res is not dev
    tst = load_results(run("pymupdf_raw", split="test", run_id="t", **bench["roots"]))
    assert tst["run_meta"]["n_pairs"] == 1  # res (inherited split test); synth2 inactive
    with pytest.raises(ValueError, match="not in the active dev split"):
        run("pymupdf_raw", split="dev", papers=["res"], run_id="x", **bench["roots"])


def test_without_active_file_core_manifest_entries_are_used(bench) -> None:
    _manifest_with_reserve(bench)
    (bench["tmp"] / "active.yaml").unlink()
    tst = load_results(run("pymupdf_raw", split="test", run_id="t", **bench["roots"]))
    assert tst["run_meta"]["n_pairs"] == 1  # synth2 (core, test); the reserve is inactive
    dev = load_results(run("pymupdf_raw", split="dev", run_id="d", **bench["roots"]))
    assert set(dev["run_meta"]["pairs"]) == {"synth/arxiv"}


@pytest.mark.parametrize("pc", [1, 4])
@pytest.mark.parametrize("split", ["test", "gen", "shadow"])
def test_blind_split_writes_aggregates_only(bench, split, pc, monkeypatch) -> None:
    _active(bench, [("synth", split, None), ("synth2", split, None)])
    seen: list[Path] = []
    real = baselines.SYSTEMS["pymupdf_raw"]

    def spy(pdf, config, llm):
        seen.append(Path(pdf))
        if "synth2" in str(pdf):
            raise RuntimeError("secret content of synth2")
        return real(pdf, config, llm)

    monkeypatch.setitem(baselines.SYSTEMS, "pymupdf_raw", spy)
    run_dir = run("pymupdf_raw", split=split, run_id=f"b-{split}", max_pages=1,
                  paper_concurrency=pc, **bench["roots"])
    assert _files(run_dir) == ["results.json", "summary.md"]
    assert all(not p.exists() for p in seen)  # temporary inputs deleted with the run
    data = load_results(run_dir)
    assert data["blind"] is True
    assert "results" not in data and "metrics" not in data
    agg = data["aggregates"]["all"]
    assert set(agg) == {"overall", "by_type", "by_tag", "subchecks"}
    assert agg["overall"]["n"] == 16 and agg["overall"]["failed"] >= 8
    meta = data["run_meta"]
    assert meta["n_pairs"] == 2 and meta["pair_status_counts"] == {"crash": 1, "ok": 1}
    assert meta["error_counts"] == [{"stage": "system", "exception": "RuntimeError",
                                     "count": 1}]
    assert "pairs" not in meta and "crashes" not in meta and "pair_errors" not in meta
    raw = (run_dir / "results.json").read_text() + (run_dir / "summary.md").read_text()
    assert "synth" not in raw.replace("synthetic", "")  # no paper ids anywhere
    assert "secret content" not in raw
    assert "ref_count_err" in data["metric_means"]
    md = (run_dir / "summary.md").read_text()
    assert "## Pass rate by type" in md and "## Document metric means" in md
    assert "by paper" not in md.lower() and "Failing tests" not in md
    if split in ("gen", "shadow"):
        assert "cross_column" not in agg["by_tag"] and f"split:{split}" not in agg["by_tag"]
    else:
        assert "cross_column" in agg["by_tag"]


def test_gen_tags_limited(bench) -> None:
    _active(bench, [("synth", "gen", None)])
    gold = bench["roots"]["gold_root"]
    spec = bench["spec"]
    tests = _tests(spec, "synth")
    tests = [t.model_copy(update={"tags": ["style:acl", "two_column", "split:gen",
                                           "cross_block", "body_only", "appendix",
                                           "cross_page", "same_block"]}) for t in tests]
    dump_tests(tests, gold / "synth" / "tests.arxiv.jsonl")
    data = load_results(run("pymupdf_raw", split="gen", run_id="g", **bench["roots"]))
    assert set(data["aggregates"]["all"]["by_tag"]) == {
        "style:acl", "two_column", "cross_block", "body_only"}


def test_gen_default_gold_root_is_gold_gen(bench, monkeypatch) -> None:
    from paperparse.bench.runner import default_gold_root

    assert default_gold_root("gen") == Path("bench/gold_gen")
    assert default_gold_root("dev") == default_gold_root("test") == Path("bench/gold")


def test_paper_rejected_for_blind_split(bench, capsys) -> None:
    r = bench["roots"]
    with pytest.raises(ValueError, match="blind"):
        run("pymupdf_raw", split="test", papers=["synth"], **r)
    args = ["run", "--system", "pymupdf_raw", "--split", "gen", "--paper", "synth",
            *_cli_roots(bench), "--reports-root", str(r["reports_root"])]
    assert cli_main(args) == 2
    assert "not allowed" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli_main(["run", "--system", "pymupdf_raw", "--split", "all", *_cli_roots(bench)])
    assert not r["reports_root"].exists() or not any(r["reports_root"].iterdir())


def test_dev_run_unchanged_and_shows_no_milestone(bench) -> None:
    run_dir = run("pymupdf_raw", split="dev", run_id="dev1", **bench["roots"])
    assert "synth/arxiv/document.json" in _files(run_dir)
    assert "synth/arxiv/document.md" in _files(run_dir)
    assert "synth/arxiv/failures.md" in _files(run_dir)
    data = load_results(run_dir)
    assert len(data["results"]) == 16 and "synth/arxiv" in data["metrics"]
    md = (run_dir / "summary.md").read_text()
    assert "no milestone yet" in md and "## Pass rate by paper" in md


def test_cli_status_uses_active_set(bench, capsys) -> None:
    _manifest_with_reserve(bench)
    assert cli_main(["status", *_cli_roots(bench)]) == 0
    out = capsys.readouterr().out
    assert "| res | test | arxiv |" in out and "| synth2 |" not in out


def test_dev_run_writes_document_md(bench) -> None:
    run_dir = run("paperparse_rules", papers=["synth"], run_id="md1", **bench["roots"])
    pair = run_dir / "synth" / "arxiv"
    doc = Document.from_json(pair / "document.json")
    assert (pair / "document.md").read_text(encoding="utf-8") == render_markdown(doc)
    meta = load_results(run_dir)["run_meta"]
    assert meta["pairs"]["synth/arxiv"]["render_error"] is None


def test_render_error_is_recorded_and_pair_still_scored(bench, monkeypatch) -> None:
    def boom(doc, **kw):
        raise ValueError("render bug")

    from paperparse.bench import runner as runner_mod
    monkeypatch.setattr(runner_mod, "render_markdown", boom)
    run_dir = run("paperparse_rules", papers=["synth"], run_id="md2", **bench["roots"])
    pair = run_dir / "synth" / "arxiv"
    assert (pair / "document.json").is_file() and not (pair / "document.md").exists()
    data = load_results(run_dir)
    pm = data["run_meta"]["pairs"]["synth/arxiv"]
    assert pm["render_error"] == "ValueError: render bug" and pm["status"] == "ok"
    assert len(data["results"]) == 8 and "synth/arxiv" in data["metrics"]


# ---------------------------------------------------------------- PKG-43 concurrency

NEW_META = ("llm_max_concurrency", "paper_concurrency", "wall_secs_elapsed", "server",
            "llm_stats_unconsumed", "context_overflows")
VOLATILE = ("started", "ended", "paper_concurrency", "llm_max_concurrency")


def _strip(x):
    """Drop run-timing and concurrency keys (recursively) before comparing two runs."""
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items()
                if k not in VOLATILE and not k.startswith("wall_secs")}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def _conc_run(bench, sub: str, pc: int, n_llm: int) -> Path:
    from helpers_llm import schema_responder

    roots = dict(bench["roots"], reports_root=bench["tmp"] / sub)
    llm = FakeLLM(schema_responder(), max_concurrency=n_llm)
    try:
        return run("paperparse", papers=["synth", "synth2"], pdf_ids=("arxiv",),
                   run_id="conc", llm=llm, paper_concurrency=pc, **roots)
    finally:
        llm.close()


def test_paper_concurrency_gives_identical_reports(bench) -> None:
    a = _conc_run(bench, "c1", 1, 1)
    b = _conc_run(bench, "c4", 4, 8)
    for pid in ("synth", "synth2"):
        da = (a / pid / "arxiv" / "document.json").read_bytes()
        assert da == (b / pid / "arxiv" / "document.json").read_bytes()
    ra, rb = load_results(a), load_results(b)
    for key in ("synth/arxiv", "synth2/arxiv"):
        pa, pb = ra["run_meta"]["pairs"][key], rb["run_meta"]["pairs"][key]
        assert pa["llm_stats"] == pb["llm_stats"] and pa["llm_stats"]
        assert pa["n_passed"] == pb["n_passed"]
    assert _strip(ra) == _strip(rb)
    for meta, pc, n in ((ra["run_meta"], 1, 1), (rb["run_meta"], 4, 8)):
        assert set(NEW_META) <= set(meta)
        assert meta["paper_concurrency"] == pc and meta["llm_max_concurrency"] == n
        assert meta["server"] == {"total_slots": None, "n_ctx_slot": None}
        assert meta["context_overflows"] == 0 and meta["wall_secs_elapsed"] > 0
        assert isinstance(meta["llm_stats_unconsumed"], dict)
    assert "- Concurrency: llm=8, papers=4" in (b / "summary.md").read_text()
    assert "Context overflows" not in (b / "summary.md").read_text()
    from paperparse.bench.report import compare
    assert "not comparable" in compare(a, b)
    assert "not comparable" not in compare(a, a)


def test_compare_old_runs_default_to_one(bench) -> None:
    from paperparse.bench.report import compare
    a = run("pymupdf_raw", papers=["synth"], run_id="old", **bench["roots"])
    data = json.loads((a / "results.json").read_text())
    for k in NEW_META:
        data["run_meta"].pop(k)
    (a / "results.json").write_text(json.dumps(data))
    b = run("pymupdf_raw", papers=["synth"], run_id="new", **bench["roots"])
    assert "not comparable" not in compare(a, b)
    c = run("pymupdf_raw", papers=["synth", "synth2"], run_id="pc2", paper_concurrency=2,
            **bench["roots"])
    assert "not comparable" in compare(a, c)


def test_cli_concurrency_flags_and_warnings(bench, capsys, monkeypatch) -> None:
    from paperparse.bench import runner as runner_mod

    seen: dict = {}
    real = runner_mod.run

    def spy(*a, **kw):
        seen.update(kw)
        out = real(*a, **kw)
        data = json.loads((out / "results.json").read_text())
        data["run_meta"].update(context_overflows=2, server={"total_slots": 1,
                                                              "n_ctx_slot": 65536})
        (out / "results.json").write_text(json.dumps(data))
        return out
    monkeypatch.setattr(runner_mod, "run", spy)
    r = bench["roots"]
    base = _cli_roots(bench) + ["--reports-root", str(r["reports_root"])]
    assert cli_main(["run", "--system", "pymupdf_raw", "--run-id", "W", "--paper", "synth",
                     "--llm-concurrency", "2", "--paper-concurrency", "3", *base]) == 0
    err = capsys.readouterr().err
    assert seen["paper_concurrency"] == 3 and seen["config"].llm.max_concurrency == 2
    assert "2 LLM request(s) overflowed" in err and "exceeds the server's 1 slot" in err
    assert cli_main(["run", "--system", "pymupdf_raw", "--run-id", "X", "--paper", "synth",
                     "--llm-concurrency", "0", *base]) == 2


def test_parse_cli_llm_concurrency(tmp_path, synth_single) -> None:
    from paperparse.cli import _build_parser, _config_from_args

    args = _build_parser().parse_args(["parse", str(synth_single[0]), "-o", "x.json",
                                       "--llm-concurrency", "4"])
    assert _config_from_args(args).llm.max_concurrency == 4


# ---------------------------------------------------------------- PKG-102 cache_prompt
def test_cache_prompt_run_meta_report_line_and_compare_note(bench) -> None:
    from paperparse.bench.report import compare
    cfg = Config.model_validate({"llm": {"cache_prompt": False}})
    a = run("pymupdf_raw", papers=["synth"], run_id="cp-on", **bench["roots"])
    b = run("pymupdf_raw", papers=["synth"], run_id="cp-off", config=cfg, **bench["roots"])
    assert load_results(a)["run_meta"]["llm_cache_prompt"] is True
    assert load_results(b)["run_meta"]["llm_cache_prompt"] is False
    assert "cache_prompt=on" in (a / "summary.md").read_text()
    assert "- Concurrency: llm=1, papers=1, cache_prompt=off" in (b / "summary.md").read_text()
    assert "cache_prompt differs" in compare(a, b)
    assert "cache_prompt differs" not in compare(a, a)


def test_cli_llm_cache_prompt_option(bench, monkeypatch) -> None:
    from paperparse.bench import runner as runner_mod
    from paperparse.cli import _build_parser, _config_from_args

    seen: dict = {}
    real = runner_mod.run

    def spy(*a, **kw):
        seen.update(kw)
        return real(*a, **kw)
    monkeypatch.setattr(runner_mod, "run", spy)
    r = bench["roots"]
    base = _cli_roots(bench) + ["--reports-root", str(r["reports_root"])]
    assert cli_main(["run", "--system", "pymupdf_raw", "--run-id", "CP", "--paper", "synth",
                     "--llm-cache-prompt", "off", *base]) == 0
    assert seen["config"].llm.cache_prompt is False
    assert cli_main(["run", "--system", "pymupdf_raw", "--run-id", "CP2", "--paper", "synth",
                     *base]) == 0
    assert seen["config"].llm.cache_prompt is True
    p = _build_parser()
    assert _config_from_args(p.parse_args(
        ["parse", "a.pdf", "-o", "x.json", "--llm-cache-prompt", "off"])).llm.cache_prompt is False
    assert _config_from_args(p.parse_args(
        ["parse", "a.pdf", "-o", "x.json", "--llm-cache-prompt", "on"])).llm.cache_prompt is True
    assert _config_from_args(p.parse_args(
        ["parse", "a.pdf", "-o", "x.json"])).llm.cache_prompt is True
