"""PKG-20261128-188 part B: ``mark-profile`` (B1), the one reader of both places (B2), ``plan`` (B11), the config
file's ``unsupported_profiles`` (B9, init side)."""

from __future__ import annotations

import io
import json
import shutil
from contextlib import redirect_stderr, redirect_stdout

import pytest
from index_helpers import run
from release_helpers import shared

from paperparse_ext.index import unsupported as U

P = "rerank-qwen3-8b"


@pytest.fixture
def idx(tmp_path_factory, tmp_path):
    return shutil.copytree(shared(tmp_path_factory, "sample"), tmp_path / "idx", symlinks=True)


def _currency(idx):
    from paperparse_ext.index.layout import Layout, read_config
    from paperparse_ext.index.stages import stage_current
    cfg = read_config(idx)
    names = sorted(p.stem for p in (idx / "state").glob("*.json") if not p.name.startswith("."))
    out = {}
    for n in names:
        try:
            out[n] = stage_current(Layout(idx), cfg, n)
        except Exception as e:  # noqa: BLE001
            out[n] = (False, type(e).__name__)
    return out


def test_b1_mark_is_written_idempotent_removable_and_changes_no_currency(idx):
    before = _currency(idx)
    rc, out, err = run("mark-profile", "--index", idx, "--profile", P, "--unsupported", "--reason",
                       "  OOM at start on this server  ")
    assert rc == 0 and out == {"profile": P, "unsupported": True, "reason": "OOM at start on this server",
                               "source": "index.json", "changed": True}, (out, err)
    cfg = json.loads((idx / "index.json").read_text())
    assert cfg["unsupported_profiles"] == {P: {"reason": "OOM at start on this server"}}
    assert "created" not in json.dumps(cfg["unsupported_profiles"])  # no wall-clock value
    rc, out, _ = run("mark-profile", "--index", idx, "--profile", P, "--unsupported", "--reason",
                     "OOM at start on this server")
    assert rc == 0 and out["changed"] is False
    assert _currency(idx) == before  # no stage hashes the marks
    rc, out, _ = run("mark-profile", "--index", idx, "--profile", P, "--supported")
    assert rc == 0 and out["changed"] is True and out["unsupported"] is False
    assert "unsupported_profiles" not in json.loads((idx / "index.json").read_text())
    rc, out, _ = run("mark-profile", "--index", idx, "--profile", P, "--supported")
    assert rc == 0 and out["changed"] is False
    assert _currency(idx) == before


@pytest.mark.parametrize("args,code", [
    (["--profile", "no-such-profile", "--unsupported", "--reason", "x"], "unknown_profile"),
    (["--profile", "llm-qwen3.8-27b", "--unsupported", "--reason", "x"], "role_refused"),
    (["--profile", "query", "--unsupported", "--reason", "x"], "role_refused"),
    (["--profile", P, "--unsupported", "--reason", "two\nlines"], "usage"),
    (["--profile", P, "--unsupported", "--reason", "   "], "usage"),
    (["--profile", P, "--unsupported", "--reason", "x" * 501], "usage"),
    (["--profile", P, "--unsupported"], "usage"),
    (["--profile", P, "--supported", "--reason", "x"], "usage"),
])
def test_b1_refusals_exit_2_with_their_code(idx, args, code):
    rc, out, _ = run("mark-profile", "--index", idx, *args)
    assert rc == 2 and out["error"]["code"] == code, out


def test_b1_default_arms_and_the_adopted_models_are_refused(idx, tmp_path):
    from paperparse_ext.findbench import sweep as S
    sw = tmp_path / "sweeps.json"
    sr = {"id": "S-R", "title": "rerank", "kind": "search", "params": {"rerank_model": ["qwen3-reranker-4b", "none"]},
          "joint": False, "default": {"rerank_model": "qwen3-reranker-4b"},
          "sets": {"primary": ["qs-g"], "must_not_lose": []}, "primary_metric": "primary_ndcg@10", "secondary": [],
          "min_gain": 2, "tiebreak": [], "needs": "none", "where": "S", "depends_on": []}
    sw.write_text(json.dumps({"schema": S.SCHEMA, "sweeps": [sr]}))
    rc, out, _ = run("mark-profile", "--index", idx, "--profile", "rerank-qwen3-4b", "--unsupported", "--reason", "x",
                     "--sweeps", sw)
    assert rc == 2 and out["error"]["code"] == "default_arm" and "S-R" in out["error"]["message"]
    # the committed sweep file: S-E's default embedder (the 0.6B arm)
    rc, out, _ = run("mark-profile", "--index", idx, "--profile", "embed-qwen3-0.6b", "--unsupported", "--reason", "x")
    assert rc == 2 and out["error"]["code"] == "default_arm"
    p = idx / "index.json"
    cfg = json.loads(p.read_text())
    cfg["sweeps_adopted"] = {"values": {"rerank_model": "qwen3-reranker-8b"}, "params": {}}
    p.write_text(json.dumps(cfg))
    rc, out, _ = run("mark-profile", "--index", idx, "--profile", P, "--unsupported", "--reason", "x")
    assert rc == 2 and out["error"]["code"] == "default_arm" and "sweeps_adopted" in out["error"]["message"]


def test_b1_marked_in_repo_cannot_be_unmarked_and_the_lock_refuses(idx, monkeypatch):
    profs = U._profiles()
    profs[P] = {**profs[P], "status": "unsupported: needs a newer vLLM", "status_note": "fails to load on 0.34"}
    monkeypatch.setattr(U, "_profiles", lambda: profs)
    rc, out, _ = run("mark-profile", "--index", idx, "--profile", P, "--supported")
    assert rc == 2 and out["error"]["code"] == "marked_in_repo"
    from paperparse_ext.index.layout import Layout
    from paperparse_ext.index.stages import Lock
    with Lock(Layout(idx), "test"):
        rc, out, _ = run("mark-profile", "--index", idx, "--profile", "rerank-qwen3-0.6b", "--unsupported",
                         "--reason", "x")
    assert rc == 4 and out["error"]["code"] == "locked"
    rc, out, _ = run("mark-profile", "--index", idx.parent / "none", "--profile", P, "--supported")
    assert rc == 3


def test_b2_one_reader_both_places_repository_wins(idx, monkeypatch):
    run("mark-profile", "--index", idx, "--profile", P, "--unsupported", "--reason", "index reason")
    run("mark-profile", "--index", idx, "--profile", "rerank-qwen3-0.6b", "--unsupported", "--reason", "small one")
    assert U.unsupported_profiles(idx) == {
        "rerank-qwen3-0.6b": {"reason": "small one", "source": "index.json"},
        P: {"reason": "index reason", "source": "index.json"}}
    profs = U._profiles()
    profs[P] = {**profs[P], "status": "unsupported", "status_note": "repo reason"}
    monkeypatch.setattr(U, "_profiles", lambda: profs)
    got = U.unsupported_profiles(idx)
    assert list(got) == sorted(got) and got[P] == {"reason": "repo reason", "source": "serve/profiles.json"}


def _plan(idx):
    from paperparse_ext.index import config
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = config.main(["plan", "--index", str(idx)])
    return rc, json.loads(out.getvalue()), err.getvalue()


def test_b11_plan_skips_marked_rows_and_warns_for_the_adopted_models(idx):
    p = idx / "index.json"
    cfg = json.loads(p.read_text())
    cfg.update(embedders=["qwen3-embedding-0.6b", "qwen3-embedding-4b"], rerank_profiles=["rerank-qwen3-4b", P])
    p.write_text(json.dumps(cfg))
    run("mark-profile", "--index", idx, "--profile", P, "--unsupported", "--reason", "does not load")
    run("mark-profile", "--index", idx, "--profile", "embed-qwen3-4b", "--unsupported", "--reason", "OOM")
    rc, plan, err = _plan(idx)
    rows = {r["stage"]: r for r in plan["stages"]}
    assert rows[f"bench 10 {P}"]["run"] is False and rows[f"bench 10 {P}"]["why"] == \
        f"profile {P} is marked unsupported: does not load"
    assert rows["bench 10 rerank-qwen3-4b"]["run"] is True
    assert rows["embed qwen3-embedding-4b"]["run"] is False and "OOM" in rows["embed qwen3-embedding-4b"]["why"]
    assert rc == 0 and plan["warnings"] == [] and plan["unsupported_profiles"][P]["source"] == "index.json"
    # the adopted reranker / embedder marked: a warning, exit 2
    cfg = json.loads(p.read_text())
    cfg["sweeps_adopted"] = {"values": {"rerank_model": "qwen3-reranker-8b", "embedder": "qwen3-embedding-4b"}}
    p.write_text(json.dumps(cfg))
    rc, plan, err = _plan(idx)
    assert rc == 2 and len(plan["warnings"]) == 2 and "WARN" in err
    assert any("rerank-qwen3-8b" in w for w in plan["warnings"]) and any("embed-qwen3-4b" in w
                                                                         for w in plan["warnings"])


def test_b9_init_config_checks_unsupported_profiles(tmp_path):
    from paperparse_ext.index.config import ConfigError, validate_config
    ok = validate_config({"unsupported_profiles": {P: {"reason": "does not load"}}})
    assert ok["unsupported_profiles"] == {P: {"reason": "does not load"}}
    for bad, needle in (({"nope": {"reason": "x"}}, "nope"), ({"llm-qwen3.8-27b": {"reason": "x"}}, "llm"),
                        ({P: {"reason": ""}}, P), ({P: "x"}, P)):
        with pytest.raises(ConfigError, match=needle):
            validate_config({"unsupported_profiles": bad})


def test_r10_reads_the_adopted_embedder_and_the_reranker_of_index_json(idx):
    """Review item 5: the build's adopted embedder (``index.adopted``: values.embedder, else embedders[0]) and
    ``index.json: reranker`` are refused; the check runs under the lock on the index.json being written."""
    p = idx / "index.json"
    cfg = json.loads(p.read_text())
    cfg.update(embedders=["qwen3-embedding-4b"], reranker="qwen3-reranker-8b")
    p.write_text(json.dumps(cfg))
    for prof, needle in (("embed-qwen3-4b", "adopted embedder"), (P, "reranker = qwen3-reranker-8b")):
        rc, out, _ = run("mark-profile", "--index", idx, "--profile", prof, "--unsupported", "--reason", "x")
        assert rc == 2 and out["error"]["code"] == "default_arm" and needle in out["error"]["message"], out
    assert "unsupported_profiles" not in json.loads(p.read_text())
    rc, out, _ = run("mark-profile", "--index", idx, "--profile", "embed-qwen3-8b", "--unsupported", "--reason", "x")
    assert rc == 0 and out["changed"]
