"""PKG-20261127-184: ``pull`` with a fake rsync, partial copies (tiers), ``tier_missing``."""

from __future__ import annotations

import json

import pytest
from index_helpers import run
from release_helpers import FakeRsync, copy, corpus_cli, release, shared

from paperparse_ext.index import pull as P
from paperparse_ext.index.release import FULL_STAYS


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    return shared(tmp_path_factory, "sample")


@pytest.fixture()
def rsync(monkeypatch):
    f = FakeRsync()
    monkeypatch.setattr(P, "run_rsync", f)
    return f


def _src(idx) -> str:
    return f"user@server:{idx}"


def _section(corpus):
    rc, paper = corpus_cli("list", "--corpus", corpus)
    pid = paper["papers"][0]["paper_id"]
    rc, gp = corpus_cli("get-paper", pid, "--corpus", corpus)
    return pid, gp["sections"][1]["section_id"]


def test_sample_pull_default_tiers_verified_and_unpacked(sample, tmp_path, rsync):
    to = tmp_path / "copy"
    rc, out, err = run("pull", "--from", _src(sample), "--to", to)
    assert rc == 0, (out, err)
    assert out["tiers_present"] == ["T1", "T2", "T3:qwen3-embedding-0.6b", "T4"]
    argv = rsync.calls[-1]
    assert argv[:4] == ["rsync", "-a", "--partial", "--copy-links"] and argv[-2] == f"user@server:{sample}/"
    pulled = json.loads((to / "pulled.json").read_text())
    assert pulled["state"] == "done" and pulled["release_sha256"] == release(sample)["release_sha256"]
    assert not (to / "reports").exists() and not (to / "papers" / "x").exists()
    pid, sid = _section(to)
    rc, sec = corpus_cli("get-section", pid, sid, "--corpus", to)
    assert rc == 0 and sec["markdown"]
    rc, res = corpus_cli("search", "widgets", "--corpus", to, "--mode", "bm25")
    assert rc == 0 and res["hits"]
    rc, out, _ = run("verify-release", "--index", to)
    assert rc == 0 and out["skipped"] > 0  # R0 / T5 not pulled: skipped, not failed
    # a second pull of the same release is a no-op that keeps every tier
    rc, out, _ = run("pull", "--from", _src(sample), "--to", to)
    assert rc == 0 and out["tiers_present"] == ["T1", "T2", "T3:qwen3-embedding-0.6b", "T4"]


def test_full_release_needs_explicit_tiers(tmp_path_factory, tmp_path, rsync):
    full = shared(tmp_path_factory, "full")
    rc, out, err = run("pull", "--from", _src(full), "--to", tmp_path / "c")
    assert rc == 2 and out["error"]["code"] == "full_release" and FULL_STAYS in out["error"]["message"]
    assert set(out["error"]["tiers"]) >= {"T1", "T2", "T3", "T4"} and "GB" in out["error"]["message"]
    assert not (tmp_path / "c" / "release.json").exists()
    rc, out, err = run("pull", "--from", _src(full), "--to", tmp_path / "c", "--tier", "T1")
    assert rc == 0 and out["tiers_present"] == ["T1"]


def test_another_build_and_foreign_target_refused(sample, tmp_path, rsync):
    other = tmp_path / "other"
    other.mkdir()
    rel = release(sample)
    (other / "release.json").write_text(json.dumps({**rel, "build_id": "pilot-9", "release_sha256": "f" * 64}))
    rc, out, _ = run("pull", "--from", _src(sample), "--to", other)
    assert rc == 2 and out["error"]["code"] == "other_build" and out["error"]["target_build"] == "pilot-9"
    junk = tmp_path / "junk"
    junk.mkdir()
    (junk / "notes.txt").write_text("x")
    rc, out, _ = run("pull", "--from", _src(sample), "--to", junk)
    assert rc == 2 and out["error"]["code"] == "target_not_empty"
    rc, out, _ = run("pull", "--from", "-oProxyCommand=x:y", "--to", tmp_path / "z")
    assert rc == 2 and out["error"]["code"] == "usage"


def test_too_little_space_names_needed_and_available(sample, tmp_path, rsync, monkeypatch):
    monkeypatch.setattr(P, "free_bytes", lambda p: 1000)
    rc, out, _ = run("pull", "--from", _src(sample), "--to", tmp_path / "c")
    assert rc == 2 and out["error"]["code"] == "no_space" and out["error"]["available"] == 1000
    rel = release(sample)
    need = sum(e["bytes"] for e in rel["files"] if e["tier"] in ("T1", "T2", "T3", "T4"))
    unpacked = sum(e.get("unpacked_bytes") or 0 for e in rel["files"] if e["path"].endswith(".tar"))
    assert out["error"]["needed"] == int(need * 1.1) + unpacked
    assert str(out["error"]["needed"]) in out["error"]["message"]


def test_interrupted_pull_leaves_no_tier_present_and_resumes(sample, tmp_path, monkeypatch):
    to = tmp_path / "c"
    broken = FakeRsync(stop_after=5)
    calls = {"n": 0}

    def first_fails(argv):
        calls["n"] += 1
        return broken(argv) if calls["n"] > 1 else FakeRsync()(argv)  # release.json arrives; the files do not

    monkeypatch.setattr(P, "run_rsync", first_fails)
    rc, out, _ = run("pull", "--from", _src(sample), "--to", to)
    assert rc == 5 and out["error"]["code"] == "rsync_failed"
    assert json.loads((to / "pulled.json").read_text())["tiers_present"] == []
    rc, res = corpus_cli("search", "widgets", "--corpus", to, "--mode", "bm25")
    assert rc != 0 or not res.get("hits")
    monkeypatch.setattr(P, "run_rsync", FakeRsync())
    rc, out, _ = run("pull", "--from", _src(sample), "--to", to)
    assert rc == 0 and "T2" in out["tiers_present"] and "T4" in out["tiers_present"]


def test_damaged_copy_is_not_present_and_is_fetched_again(sample, tmp_path, monkeypatch):
    src = copy(sample, tmp_path / "src")
    to = tmp_path / "c"
    monkeypatch.setattr(P, "run_rsync", FakeRsync())
    rc, out, _ = run("pull", "--from", _src(src), "--to", to)
    assert rc == 0
    p = src / "corpus.sqlite"  # the source changes under the release: the copy does not verify
    b = bytearray(p.read_bytes())
    b[100] ^= 1
    p.write_bytes(bytes(b))
    (to / "corpus.sqlite").unlink()
    rc, out, _ = run("pull", "--from", _src(src), "--to", to)
    assert rc == 1 and out["error"]["code"] == "not_verified"
    present = json.loads((to / "pulled.json").read_text())["tiers_present"]
    assert "T2" not in present and "T1" in present and not (to / "corpus.sqlite").exists()


def test_t1_only_copy_searches_cards_and_refuses_text(sample, tmp_path, rsync):
    to = tmp_path / "c"
    rc, out, _ = run("pull", "--from", _src(sample), "--to", to, "--tier", "T1")
    assert rc == 0 and out["tiers_present"] == ["T1"] and not (to / "corpus.sqlite").exists()
    rc, res = corpus_cli("search", "widgets", "--corpus", to, "--target", "paper", "--mode", "bm25")
    assert rc == 0, res
    assert res["hits"] and res["lists"].get("card-bm25") and res["degraded"][0].startswith("partial corpus")
    h = res["hits"][0]
    assert h["kind"] == "paper" and h["card"]["text"] and h["title"]
    rc, res = corpus_cli("get-section", h["paper_id"], "s001", "--corpus", to)
    assert rc == 3 and res["error"]["code"] == "tier_missing"
    rc, res = corpus_cli("get-paper", h["paper_id"], "--corpus", to)
    assert rc == 3 and res["error"]["code"] == "tier_missing"


def test_model_filter_and_unknown_tier(sample, tmp_path, rsync):
    rc, out, _ = run("pull", "--from", _src(sample), "--to", tmp_path / "a", "--tier", "T9")
    assert rc == 2
    rc, out, _ = run("pull", "--from", _src(sample), "--to", tmp_path / "b", "--tier", "T3", "--model", "nope")
    assert rc == 2 and "nope" in out["error"]["message"]
    rc, out, _ = run("pull", "--from", _src(sample), "--to", tmp_path / "c", "--tier", "T3",
                     "--model", "qwen3-embedding-0.6b", "--bwlimit", "500")
    assert rc == 0 and out["tiers_present"] == ["T3:qwen3-embedding-0.6b"]
    assert "--bwlimit=500" in rsync.calls[-1]
