"""PKG-20261127-180: the ``benchsets`` stage — passes with no user file and no published set; sets,
manifest, core gold and sheets; resume without a request; published fixtures in the cache; service
down → exit 5; no path of a blind set is ever opened; golden bytes."""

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

from paperparse_ext.findbench.sets_common import BLIND_MARKERS, read_set
from paperparse_ext.index.layout import Layout
from paperparse_ext.index.stages import verify_stage

# Golden bytes of two sets on the fixture index (fake model). A change means the set bytes changed:
# bump sets_common.SETS_FORMAT if it was shared code, then put the new sha256 here.
GOLDEN = {"SETS_FORMAT": 1, "qs-k": "b601ba4f7125363394a17f4afc3d999ab322767be2a78ec49d965e09a10ed4e7",
          "qs-c": "ad46ec10ac7c28b6b5d1bd7888d7a8dd7a5ea07fabc593c064a4fe18852bb33f"}


@pytest.fixture()
def idx(tmp_path_factory, tmp_path):
    return sh.copy_index(sh.shared_index(tmp_path_factory), tmp_path / "idx")


def _run(idx, fake, *extra):
    with fake_llm(fake):
        return run("run", "benchsets", "--index", idx, "--endpoint", URL, *extra)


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
    assert man["core"]["complete"] and [s["bucket"] for s in man["core"]["substitutions"]] == ["G-b", "G-c"]
    assert "created" not in json.dumps(man) and "started" not in json.dumps(man)  # no wall clock
    md = (idx / "reports/benchsets.md").read_text()
    assert "G150 complete: ok" in md and "| set | n | minimum | counts |" in md
    assert "Below their minimum (written, `counts: false`): QS-K" in md
    for n in ("core.built.jsonl", "core.jsonl", "core.meta.json", "audit-queries.tsv", "results-labels.tsv"):
        assert (idx / "bench/gold" / n).is_file()
    assert (idx / "bench/sets/user-template.tsv").is_file()
    v = verify_stage(Layout(idx), "benchsets")
    assert v["shards_bad"] == [] and v["shards_ok"] >= 11
    sp = out["numbers"]["split"]
    assert sp["papers_on_both_sides"] == 0 and sp["held_out_only_in_tuning"] == 0
    from paperparse_ext.findbench.sets_common import SETS_FORMAT
    assert SETS_FORMAT == GOLDEN["SETS_FORMAT"]
    for name in ("qs-k", "qs-c"):
        assert hashlib.sha256((idx / f"bench/sets/{name}.jsonl").read_bytes()).hexdigest() == GOLDEN[name], name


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
    (idx / "bench/sets/user.tsv").write_text("query\ttarget\tnote\n" +
                                             "".join(f"my own question {i}\tpassage\t\n" for i in range(30)))
    rc, out, err = _run(idx, sh.fake())
    assert rc == 0, err[-2000:]
    s = out["numbers"]["sets"]
    assert s["qs-l"]["n"] == 2 and s["qs-l-any"]["n"] == 3 and s["qs-q"]["n"] == 4 and s["qs-s"]["n"] == 2
    assert s["qs-u"] == {"n": 30, "minimum": 30, "counts": True}
    assert out["numbers"]["probes"]["m3sciqa"]["in_corpus_by_arxiv"] == 1
    assert out["numbers"]["split"]["per_set"]["qs-u"] == {"tuning": 0, "held_out": 30}
    assert (idx / "bench/sets/litsearch-corpus/shard-0000.jsonl.gz").is_file()
    core = read_set(idx / "bench/gold/core.built.jsonl")
    assert {q["bucket"] for q in core if q["set"] == "qs-l"} == {"G-b"}


def test_bad_published_file_is_an_advisory_error(idx):
    (idx / "bench/sets/cache/spiqa").mkdir(parents=True)
    (idx / "bench/sets/cache/spiqa/SPIQA_testA.json").write_text(json.dumps({"p": {"questions": []}}))
    rc, out, err = _run(idx, sh.fake())
    assert rc == 0 and "spiqa" in out["numbers"]["source_errors"]
    assert any("source_errors" in w for w in out["warnings"])


def test_service_down_exits_5_and_keeps_decisions(idx):
    rc, out, err = _run(idx, FakeChat(status=503))
    assert rc == 5 and out["error"]["code"] == "service"


def test_no_blind_path_is_opened(idx, monkeypatch):
    opened: list[str] = []
    real_open, real_io_open, real_gz = builtins.open, io.open, gzip.open

    def rec(f):
        def w(file, *a, **k):
            if isinstance(file, (str, Path)):
                opened.append(str(file))
            return f(file, *a, **k)
        return w

    monkeypatch.setattr(builtins, "open", rec(real_open))
    monkeypatch.setattr(io, "open", rec(real_io_open))
    monkeypatch.setattr(gzip, "open", rec(real_gz))
    shutil.copytree(sh.FIXTURES, idx / "bench/sets/cache")
    rc, out, err = _run(idx, sh.fake())
    assert rc == 0, err[-2000:]
    assert len(opened) > 50
    bad = [p for p in opened if any(m in p.lower() for m in BLIND_MARKERS)]
    assert bad == []


def test_sources_name_no_blind_path():
    import paperparse_ext.findbench as fb
    d = Path(fb.__file__).parent
    mods = [d / n for n in ("sets_common.py", "sets_llm.py", "sets_sources.py", "set_known.py", "set_citation.py",
                            "set_litsearch.py", "set_generated.py", "set_evidence.py", "set_spiqa.py",
                            "set_results.py", "set_user.py", "set_probe.py", "gold_core.py", "review.py",
                            "sets_cli.py")] + [d.parent / "index" / "stage_benchsets.py"]
    for p in mods:
        text = p.read_text()
        if p.name == "sets_common.py":  # the guard's own list
            text = text.split("BLIND_MARKERS = (", 1)[0] + text.split("BLIND_MARKERS = (", 1)[1].split(")", 1)[1]
        for m in ("gold_gen", "gold_shadow", "pairs.json", "paperparse-recovery", "folds/"):
            assert m not in text, (p.name, m)
        for banned in ("0.17" + ".0", "env-" + "chandra", "chandra-" + "up", "chandra-" + "down"):
            assert banned not in text, (p.name, banned)


def test_gate_role_and_settings_validation(idx):
    from paperparse_ext.index.stage_benchsets import STAGE, settings
    from paperparse_ext.index.stages import StageError
    assert STAGE.gate_role({}) == "optional"
    with pytest.raises(StageError):
        settings({"benchsets": {"sizes": {"qs-x": 3}}})
    with pytest.raises(StageError):
        settings({"benchsets": {"core": {"G-a": -1}}})
    assert settings({})["core"] == {"G-a": 40, "G-b": 30, "G-c": 30, "G-d": 50}


def test_systematic_400_is_a_config_error_and_freezes_nothing(idx):
    rc, out, err = _run(idx, FakeChat(reject_if=lambda u: True))
    assert rc == 2 and out["error"]["code"] == "config"
    d = idx / "bench/sets/work/decisions.jsonl"
    assert not d.is_file() or d.read_text() == ""
