"""PKG-20261127-180: the ``benchsets`` stage — passes with no user file and no published set; sets,
manifest, split preview, core gold and sheets; resume without a request; published fixtures in the
cache; gold apply recorded for verify; corrupted artifacts caught; service down → exit 5; systematic
HTTP 400 → config error; no path of a blind set is ever opened; golden bytes."""

from __future__ import annotations

import builtins
import gzip
import hashlib
import io
import json
import shutil
from pathlib import Path

import pytest
import sets_helpers as sh
from index_helpers import run
from llm_helpers import URL, FakeChat, fake_llm

from paperparse_ext.findbench.sets_common import read_set
from paperparse_ext.index.layout import Layout
from paperparse_ext.index.stages import verify_stage

# Golden bytes of two sets on the fixture index (fake model). A change means the set bytes changed:
# bump sets_common.SETS_FORMAT if it was shared code, then put the new sha256 here.
GOLDEN = {"SETS_FORMAT": 2, "qs-k": "5b7a54c14bc810251d3cba771e7b54a21e73e29c18388947dc25fe37a06a1aac",
          "qs-c": "7793a1af46000e8d649ff789a753c2efe44c880421e6265fa1811b73d743be36"}


@pytest.fixture()
def idx(tmp_path_factory, tmp_path):
    return sh.copy_index(sh.shared_index(tmp_path_factory), tmp_path / "idx")


def _run(idx, fake, *extra):
    with fake_llm(fake):
        return run("run", "benchsets", "--index", idx, "--endpoint", URL, *extra)


def _checks(out) -> dict:
    return {c["name"]: c for c in out["checks"]}


def test_stage_passes_without_user_file_or_published_sets(idx):
    f = sh.fake()
    rc, out, err = _run(idx, f)
    assert rc == 0, (out, err[-2000:])
    assert out["gate"] == "pass" and any("sets_below_minimum" in w for w in out["warnings"])
    man = json.loads((idx / "bench/sets/manifest.json").read_text())
    assert set(man["sets"]) == {"qs-k", "qs-c", "qs-l", "qs-l-any", "qs-l-prime", "qs-g", "qs-q", "qs-s", "qs-r", "qs-u"}
    assert man["sets"]["qs-u"]["n"] == 0 and man["sets"]["qs-u"]["counts"] is False
    assert man["sets"]["qs-l"]["n"] == 0 and man["sets"]["qs-q"]["n"] == 0 and man["sets"]["qs-s"]["n"] == 0
    assert man["sets"]["qs-c"]["origins"] == {"citation": 10, "variant:llm": 10}
    assert man["sets"]["qs-g"]["ease"]["longest_ngram"]["n"] == 16
    assert man["core"]["complete"] and [s["bucket"] for s in man["core"]["substitutions"]] == ["G-b", "G-c"]
    assert "created" not in json.dumps(man) and "started" not in json.dumps(man)  # no wall clock
    md = (idx / "reports/benchsets.md").read_text()
    assert "G150 complete: ok" in md and "| set | n | minimum | counts |" in md
    assert "Below their minimum (written, `counts: false`): QS-K" in md
    for n in ("core.built.jsonl", "core.jsonl", "core.meta.json", "audit-queries.tsv", "results-labels.tsv"):
        assert (idx / "bench/gold" / n).is_file()
    assert (idx / "bench/sets/user-template.tsv").is_file() and (idx / "bench/sets/split-preview.json").is_file()
    v = verify_stage(Layout(idx), "benchsets")
    assert v["shards_bad"] == [] and v["shards_ok"] >= 14
    c = _checks(out)
    for name in ("split_components_on_both_sides", "split_held_out_only_in_tuning", "split_unassigned",
                 "eligible_without_chunk_lines", "title_leak", "results_value_leak"):
        assert c[name]["ok"] and c[name]["value"] == 0, name
    assert 0 < out["numbers"]["split"]["largest_component_share"] <= 1
    from paperparse_ext.findbench.sets_common import SETS_FORMAT
    assert SETS_FORMAT == GOLDEN["SETS_FORMAT"]
    for name in ("qs-k", "qs-c"):
        got = hashlib.sha256((idx / f"bench/sets/{name}.jsonl").read_bytes()).hexdigest()
        assert got == GOLDEN[name], (name, got)


def test_rerun_asks_nothing_and_gives_the_same_bytes(idx):
    rc, out, _ = _run(idx, sh.fake())
    assert rc == 0
    before = {p.name: p.read_bytes() for p in (idx / "bench/sets").glob("*.jsonl")}
    f2 = sh.fake()
    rc, out2, err = _run(idx, f2, "--redo")
    assert rc == 0, err[-2000:]
    assert f2.calls == [] and out2["numbers"]["llm"]["asked_now"]["calls"] == 0
    assert {p.name: p.read_bytes() for p in (idx / "bench/sets").glob("*.jsonl")} == before


def test_published_fixtures_and_user_file_enter(idx):
    shutil.copytree(sh.FIXTURES, idx / "bench/sets/cache")
    (idx / "bench/sets/cache/qasper/dataset_infos.json").write_text('{"qasper": {"features": {}}}')  # never read
    (idx / "bench/sets/user.tsv").write_text("query\ttarget\tnote\n" +
                                             "".join(f"my own question {i}\tpassage\t\n" for i in range(30)))
    rc, out, err = _run(idx, sh.fake())
    assert rc == 0, err[-2000:]
    s = out["numbers"]["sets"]
    assert s["qs-l"]["n"] == 2 and s["qs-l-any"]["n"] == 3 and s["qs-q"]["n"] == 4 and s["qs-s"]["n"] == 2
    assert s["qs-u"] == {"n": 30, "minimum": 30, "counts": True} and out["numbers"]["source_errors"] == {}
    assert out["numbers"]["probes"]["m3sciqa"]["in_corpus_by_arxiv"] == 1
    assert out["numbers"]["split"]["per_set"]["qs-u"] == {"tuning": 0, "held_out": 30, "excluded": 0}
    assert (idx / "bench/sets/litsearch-corpus/shard-0000.jsonl.gz").is_file()
    core = read_set(idx / "bench/gold/core.built.jsonl")
    assert {q["bucket"] for q in core if q["set"] == "qs-l"} == {"G-b"}
    # the LitSearch export shrinks to nothing: its shards go, verify stays clean
    shutil.rmtree(idx / "bench/sets/cache/litsearch")
    rc, out, err = _run(idx, sh.fake(), "--redo")
    assert rc == 0, err[-2000:]
    assert not list((idx / "bench/sets/litsearch-corpus").glob("*.gz"))
    assert verify_stage(Layout(idx), "benchsets")["shards_bad"] == []


def test_gold_apply_is_recorded_and_tampering_is_caught(idx):
    from paperparse_ext.findbench import gold_core, review
    rc, out, _ = _run(idx, sh.fake())
    assert rc == 0
    g = idx / "bench/gold"
    head, rows = review.read_tsv(g / gold_core.AUDIT_SHEET)
    rows = [dict(r, verdict="drop") if i == 0 else r for i, (_, r) in enumerate(rows)]
    review.write_tsv(g / gold_core.AUDIT_SHEET, head, rows)
    res = gold_core.apply_sheet(idx, g / gold_core.AUDIT_SHEET)
    assert res["applied"] == 1
    assert verify_stage(Layout(idx), "benchsets")["shards_bad"] == []
    # a hand-edited set file (same records, other formatting) is a mismatch
    p = idx / "bench/sets/qs-k.jsonl"
    p.write_text("\n".join(json.dumps(json.loads(x), indent=None) for x in p.read_text().splitlines()) + "\n")
    from paperparse_ext.index.stages import Context, load_config, load_manifest
    from paperparse_ext.index.stage_benchsets import STAGE
    from paperparse_ext.index.stages import StageResult
    ctx = Context(Layout(idx), load_config(Layout(idx)), STAGE, load_manifest(Layout(idx), "benchsets"))
    ctx.result = StageResult(numbers=out["numbers"])
    c = {x.name: x for x in STAGE.checks(ctx)}
    assert not c["set_files_mismatch"].ok and c["set_files_mismatch"].value >= 1
    # a corpus that cannot load makes the leak checks fail, never pass silently
    (idx / "meta/arxiv-meta.jsonl").write_text("{ not json\n")
    c = {x.name: x for x in STAGE.checks(ctx)}
    assert not c["title_leak"].ok and c["title_leak"].value is None


def test_bad_published_file_is_an_advisory_error(idx):
    (idx / "bench/sets/cache/spiqa").mkdir(parents=True)
    (idx / "bench/sets/cache/spiqa/SPIQA_testA.json").write_text(json.dumps({"p": {"questions": []}}))
    rc, out, err = _run(idx, sh.fake())
    assert rc == 0 and "spiqa" in out["numbers"]["source_errors"]
    assert any("source_errors" in w for w in out["warnings"])


def test_service_down_exits_5(idx):
    rc, out, err = _run(idx, FakeChat(status=503))
    assert rc == 5 and out["error"]["code"] == "service"


def test_systematic_400_is_a_config_error_and_freezes_nothing(idx):
    rc, out, err = _run(idx, FakeChat(reject_if=lambda u: True))
    assert rc == 2 and out["error"]["code"] == "config"
    d = idx / "bench/sets/work/decisions.jsonl"
    assert not d.is_file() or d.read_text() == ""


def test_held_400s_are_logged_once_another_answer_arrives(tmp_path):
    """Pool level: early 400s are held across runs, logged when a normal answer comes, dropped on stop."""
    from llm_helpers import fake_llm as fl

    from paperparse_ext.findbench.sets_llm import QUERY_SCHEMA
    calls = {"n": 0}

    def ans(user, attempt):
        return {"query": "fine"}

    f = FakeChat(answer=ans, reject_if=lambda u: "bad" in u)
    logged = []
    with fl(f):
        pool = sh.pool(f, tmp_path)

        def fn(asker, item):
            calls["n"] += 1
            q, why = asker.query(item)
            return {"outcome": "dropped", "why": why} if q is None else {"outcome": "accepted", "query": q}

        pool.run(["bad 1", "bad 2"], fn, lambda it, d: logged.append((it, d["why"] if "why" in d else "ok")))
        assert logged == [] and len(pool.held) == 2
        pool.run(["good"], fn, lambda it, d: logged.append((it, d.get("why", "ok"))))
    assert sorted(logged) == [("bad 1", "input_rejected"), ("bad 2", "input_rejected"), ("good", "ok")]
    assert QUERY_SCHEMA["properties"]["query"]["maxLength"] == 400


def test_no_blind_path_is_opened(idx, monkeypatch):
    from paperparse_ext.findbench.sets_common import BLIND_COMPONENTS
    opened: list[str] = []
    real_open, real_io_open, real_gz = builtins.open, io.open, gzip.open

    def rec(f):
        def w(file, *a, **k):
            if isinstance(file, (str, Path)):
                opened.append(str(Path(file).resolve()))
            return f(file, *a, **k)
        return w

    monkeypatch.setattr(builtins, "open", rec(real_open))
    monkeypatch.setattr(io, "open", rec(real_io_open))
    monkeypatch.setattr(gzip, "open", rec(real_gz))
    shutil.copytree(sh.FIXTURES, idx / "bench/sets/cache")
    rc, out, err = _run(idx, sh.fake())
    assert rc == 0, err[-2000:]
    assert len(opened) > 50
    bad = [p for p in opened if any(part.lower() in BLIND_COMPONENTS for part in Path(p).parts)
           or "/folds/" in p.lower()]
    assert bad == []


def test_a_symlinked_cache_into_a_blind_dir_is_refused(idx, tmp_path):
    fake = tmp_path / "elsewhere" / "gold_shadow" / "litsearch"  # a fake directory, never a real blind file
    fake.mkdir(parents=True)
    shutil.copy(sh.FIXTURES / "litsearch" / "query.jsonl", fake / "query.jsonl")
    (idx / "bench/sets/cache").mkdir(parents=True)
    (idx / "bench/sets/cache/litsearch").symlink_to(fake)
    rc, out, err = _run(idx, sh.fake())
    assert rc == 1 and "blind set" in out["error"]["message"]


def test_sources_name_no_blind_path():
    import paperparse_ext.findbench as fb
    d = Path(fb.__file__).parent
    mods = [d / n for n in ("sets_common.py", "sets_llm.py", "sets_sources.py", "set_known.py", "set_citation.py",
                            "set_litsearch.py", "set_generated.py", "set_evidence.py", "set_spiqa.py",
                            "set_results.py", "set_user.py", "set_probe.py", "gold_core.py", "review.py",
                            "sets_cli.py")] + [d.parent / "index" / "stage_benchsets.py"]
    for p in mods:
        text = p.read_text()
        if p.name == "sets_common.py":  # the guard's own lists
            text = "".join(ln for ln in text.splitlines(True) if "BLIND_COMPONENTS = " not in ln
                           and "FOLD_BLIND = " not in ln)
        for m in ("gold_gen", "gold_shadow", "pairs.json", "paperparse-recovery"):
            assert m not in text, (p.name, m)
        for banned in ("0.17" + ".0", "env-" + "chandra", "chandra-" + "up", "chandra-" + "down"):
            assert banned not in text, (p.name, banned)


def test_gate_role_settings_and_code_hash():
    from paperparse_ext.index.stage_benchsets import STAGE, settings
    from paperparse_ext.index.stages import StageError
    assert STAGE.gate_role({}) == "ran"
    with pytest.raises(StageError):
        settings({"benchsets": {"sizes": {"qs-x": 3}}})
    with pytest.raises(StageError):
        settings({"benchsets": {"core": {"G-a": -1}}})
    assert settings({})["core"] == {"G-a": 40, "G-b": 30, "G-c": 30, "G-d": 50}
    names = {p.name for p in STAGE.code_files()}
    assert "stage_benchsets.py" in names and "set_results.py" in names and "sets_common.py" not in names
    assert {"SETS_FORMAT", "FILTER_FORMAT"} <= set(STAGE.format_versions())
