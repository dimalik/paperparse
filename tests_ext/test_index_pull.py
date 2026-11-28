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
    assert argv[:6] == ["rsync", "-a", "--partial", "--copy-links", "--protect-args", "--from0"]
    assert argv[-2] == f"user@server:{sample}/" and argv[argv.index("-e") + 1] == "ssh -o BatchMode=yes"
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


def _edit_release(src, fn, *, rehash=True):
    from paperparse_ext.index.release import release_sha256
    rel = release(src)
    fn(rel)
    if rehash:
        rel["release_sha256"] = release_sha256(rel)
    (src / "release.json").write_text(json.dumps(rel))


@pytest.mark.parametrize("path", ["../evil", "/etc/passwd", "-rf", "a/../../b", "x\nnew", "ok/./x", ""])
def test_unsafe_manifest_paths_refused_before_any_use(sample, tmp_path, rsync, path):
    src = copy(sample, tmp_path / "src")
    _edit_release(src, lambda r: r["files"].append({"path": path, "bytes": 1, "sha256": "0" * 64, "tier": "T1"}))
    rc, out, _ = run("pull", "--from", _src(src), "--to", tmp_path / "c")
    assert rc == 2 and out["error"]["code"] == "bad_release" and "unusable" in out["error"]["message"]
    assert not (tmp_path / "c" / "release.json").exists() and len(rsync.calls) == 1  # only release.json was fetched
    from paperparse_ext.index.release import verify
    res = verify(src)  # the same check in verify: never opened, a failure
    assert not res["ok"] and any(b["reason"].startswith("unsafe") for b in res["bad"])


def test_unsafe_paper_id_in_a_figure_tree_is_refused(sample, tmp_path, rsync):
    src = copy(sample, tmp_path / "src")
    _edit_release(src, lambda r: next(e for e in r["files"] if e.get("kind") == "tree")["papers"].append("../../x"))
    rc, out, _ = run("pull", "--from", _src(src), "--to", tmp_path / "c")
    assert rc == 2 and out["error"]["code"] == "bad_release"


def test_release_json_that_does_not_hash_is_refused(sample, tmp_path, rsync):
    src = copy(sample, tmp_path / "src")
    _edit_release(src, lambda r: r["files"][0].update(bytes=r["files"][0]["bytes"] + 1), rehash=False)
    rc, out, _ = run("pull", "--from", _src(src), "--to", tmp_path / "c")
    assert rc == 2 and out["error"]["code"] == "bad_release" and "release_sha256" in out["error"]["message"]


def test_interrupted_repull_with_corpus_sqlite_present(sample, tmp_path, monkeypatch):
    to = tmp_path / "c"
    monkeypatch.setattr(P, "run_rsync", FakeRsync())
    assert run("pull", "--from", _src(sample), "--to", to)[0] == 0
    calls = {"n": 0}

    def second(argv):
        calls["n"] += 1
        return FakeRsync()(argv) if calls["n"] == 1 else 23  # release.json comes, the files do not

    monkeypatch.setattr(P, "run_rsync", second)
    rc, out, _ = run("pull", "--from", _src(sample), "--to", to)
    assert rc == 5 and (to / "corpus.sqlite").is_file()
    pulled = json.loads((to / "pulled.json").read_text())
    assert pulled["state"] == "pulling" and "T2" not in pulled["tiers_present"]
    rc, res = corpus_cli("search", "widgets", "--corpus", to, "--mode", "bm25")  # corpus.sqlite is not opened
    assert rc == 0 and res["degraded"][0].startswith("partial corpus") and res["hits"] == []
    rc, res = corpus_cli("get-chunk", "anything", "--corpus", to)
    assert rc == 3 and res["error"]["code"] == "tier_missing"
    rc, out, _ = run("verify-release", "--index", to)
    assert rc == 1 and out["pulled_state"] == "pulling"
    monkeypatch.setattr(P, "run_rsync", FakeRsync())
    assert run("pull", "--from", _src(sample), "--to", to)[0] == 0
    assert run("verify-release", "--index", to)[0] == 0


def test_mutable_files_are_never_overwritten_by_a_repull(sample, tmp_path, rsync):
    to = tmp_path / "c"
    assert run("pull", "--from", _src(sample), "--to", to)[0] == 0
    mine = to / "state" / "lex.json"
    mine.write_text('{"local": "regress --update wrote this"}')
    rc, out, _ = run("pull", "--from", _src(sample), "--to", to)
    assert rc == 0 and mine.read_text() == '{"local": "regress --update wrote this"}'
    passes = {tuple(n for n in names): argv for names, argv in zip(rsync.lists, rsync.calls)}
    mutable = [argv for names, argv in passes.items() if "state/lex.json" in names]
    assert mutable and all("--ignore-existing" in a for a in mutable)
    assert not any("state/lex.json" in names for names, argv in passes.items() if "--ignore-existing" not in argv)


def test_space_check_counts_same_size_wrong_hash_files(sample, tmp_path, rsync, monkeypatch):
    to = tmp_path / "c"
    assert run("pull", "--from", _src(sample), "--to", to)[0] == 0
    monkeypatch.setattr(P, "free_bytes", lambda p: 1000)
    assert run("pull", "--from", _src(sample), "--to", to)[0] == 0  # nothing to transfer: no space needed
    p = to / "corpus.sqlite"
    b = bytearray(p.read_bytes())
    b[200] ^= 1
    p.write_bytes(bytes(b))  # same size, other content
    rc, out, _ = run("pull", "--from", _src(sample), "--to", to)
    assert rc == 2 and out["error"]["code"] == "no_space"
    assert out["error"]["needed"] == int(p.stat().st_size * 1.1)


def test_ssh_options_and_figure_trees_with_checksum(sample, tmp_path, rsync, monkeypatch):
    monkeypatch.setenv("PAPERPARSE_REMOTE_SSH_OPTS", "-p 2222 -o 'ProxyJump=jump host'")
    rc, out, _ = run("pull", "--from", _src(sample), "--to", tmp_path / "c", "--tier", "T5")
    assert rc == 0 and out["tiers_present"] == ["T5"]
    e = rsync.calls[-1][rsync.calls[-1].index("-e") + 1]
    assert e == "ssh -o BatchMode=yes -p 2222 -o 'ProxyJump=jump host'"
    assert "--checksum" in rsync.calls[-1] and "-r" in rsync.calls[-1]
    assert all(n.startswith("papers/") and n.endswith("/figures") for n in rsync.lists[-1])


@pytest.mark.parametrize("entry", [
    {"path": "release.json", "tier": "T1"}, {"path": "pulled.json", "tier": "T1"},
    {"path": "papers/aaaa000000000000/paper.json", "tier": "T4"}, {"path": "run/x.pid", "tier": "X"},
    {"path": "sessions/s1/find.json", "tier": "X"}, {"path": "release-files-sample.txt", "tier": "X"},
    {"path": "state/.lock", "tier": "T1"}, {"path": "corpus.sqlite", "tier": "T1"},  # tier does not match the path
    {"path": "papers/x/figures", "tier": "T5", "kind": "tree", "papers": []}])
def test_reserved_names_are_refused_up_front(sample, tmp_path, rsync, entry):
    src = copy(sample, tmp_path / "src")
    _edit_release(src, lambda r: r["files"].append({"bytes": 1, "sha256": "0" * 64, **entry}))
    rc, out, _ = run("pull", "--from", _src(src), "--to", tmp_path / "c")
    assert rc == 2 and out["error"]["code"] == "bad_release" and len(rsync.calls) == 1
