"""PKG-20261128-189: ``export`` → carry → ``pull --from-dir`` (no SSH, no network): the round trip equals the SSH
pull, damaged / stale / hostile / missing / truncated bundles are refused with the pull's codes, an interrupted
import resumes, parts stay under the size limit, the export resumes by hash."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path

import pytest
from index_helpers import run
from release_helpers import FakeRsync, copy, corpus_cli, release, shared

from paperparse_ext.index import pull as P
from paperparse_ext.index import transfer as T
from paperparse_ext.index.release import FULL_STAYS, release_sha256


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    """The shared sample release plus a ``bench/`` (tier B), released again."""
    idx = copy(shared(tmp_path_factory, "sample"), tmp_path_factory.mktemp("sample-b") / "idx")
    (idx / "bench" / "runs").mkdir(parents=True, exist_ok=True)
    (idx / "bench" / "runs" / "ladder-1.jsonl").write_text('{"qid": "q000", "hits": []}\n')
    (idx / "bench" / "judgments.jsonl").write_text('{"qid": "q000", "grade": 2}\n')
    rc, out, err = run("run", "release", "--index", idx, "--redo", "--allow-incomplete-sweeps")
    assert rc == 0, (out, err[-3000:])
    assert "B" in release(idx)["tiers"]
    return idx


@pytest.fixture(scope="module")
def bundle(sample, tmp_path_factory):
    """One exported bundle of the sample (default tiers + B, small parts, two extra files); read-only users."""
    base = tmp_path_factory.mktemp("bundle")
    extra = base / "reports-x.tar.gz"
    extra.write_bytes(b"report archive bytes")
    ref = base / "rerank-smoke.json"
    ref.write_text('{"reference": {}}')
    rc, out, err = run("export", "--index", sample, "--out", base / "b", "--tier", "T1", "--tier", "T2", "--tier", "T3",
                       "--tier", "T4", "--tier", "B", "--add", extra, "--add", ref, "--part-bytes", 65536)
    assert rc == 0, (out, err)
    return base / "b"


def _tree(root: Path, skip=("pulled.json",)) -> dict:
    out = {}
    for p in sorted(Path(root).rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_file() and rel not in skip and not any(x.startswith(".") for x in rel.split("/")):
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _copy_bundle(bundle: Path, dst: Path) -> Path:
    shutil.copytree(bundle, dst)
    return dst


def test_round_trip_equals_the_ssh_pull_and_searches(sample, bundle, tmp_path, monkeypatch):
    b = json.loads((bundle / "bundle.json").read_text())
    assert len(b["parts"]) > 1 and all(x["bytes"] <= 65536 for x in b["parts"])
    assert (bundle / "README.txt").read_text().count("pull --from-dir") == 1
    assert (bundle / "release.json").read_bytes() == (sample / "release.json").read_bytes()
    lines = (bundle / "MANIFEST.sha256").read_text().splitlines()
    assert [ln.split("  ")[1] for ln in lines][:2] == ["release.json", "bundle.json"]
    assert {"extra/reports-x.tar.gz", "extra/rerank-smoke.json"} <= {ln.split("  ")[1] for ln in lines}
    to = tmp_path / "laptop"
    rc, out, err = run("pull", "--from-dir", bundle, "--to", to)
    assert rc == 0, (out, err)
    assert out["tiers_present"] == ["B", "T1", "T2", "T3:qwen3-embedding-0.6b", "T4"]
    assert [x["name"] for x in out["extras"]] == ["reports-x.tar.gz", "rerank-smoke.json"]
    pulled = json.loads((to / "pulled.json").read_text())
    assert pulled["state"] == "done" and pulled["from"] == f"dir:{bundle}"
    # the SSH pull of the same tiers gives the same files with the same bytes
    monkeypatch.setattr(P, "run_rsync", FakeRsync())
    ssh = tmp_path / "ssh"
    rc, out2, _ = run("pull", "--from", f"user@server:{sample}", "--to", ssh, "--tier", "T1", "--tier", "T2", "--tier",
                      "T3", "--tier", "T4", "--tier", "B")
    assert rc == 0 and out2["tiers_present"] == out["tiers_present"]
    assert _tree(to) == _tree(ssh)
    rc, v, _ = run("verify-release", "--index", to)
    assert rc == 0, v
    rc, res = corpus_cli("search", "widgets", "--corpus", to, "--mode", "bm25")
    assert rc == 0 and res["hits"]
    rc, paper = corpus_cli("list", "--corpus", to)
    pid = paper["papers"][0]["paper_id"]
    rc, gp = corpus_cli("get-paper", pid, "--corpus", to)
    assert rc == 0 and gp["sections"]
    # again: a no-op that keeps every tier (every file kept)
    rc, out3, _ = run("pull", "--from-dir", bundle, "--to", to)
    assert rc == 0 and out3["members"]["written"] == 0 and out3["tiers_present"] == out["tiers_present"]


def test_the_stream_is_the_tar_tarfile_writes_and_parts_concatenate(sample):
    rel = release(sample)
    _, entries = P.select(rel, ["T1", "T5"], None)
    st, parts = T.stream_layout(sample, entries, 4096)
    data = b"".join(b"".join(st.chunks(a, b)) for a, b in parts)
    assert len(data) == st.total and all(b - a <= 4096 for a, b in parts)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT, encoding="utf-8") as tar:
        for name, path in T._members(sample, entries):
            raw = path.read_bytes()
            tar.addfile(T._tarinfo(name, len(raw)), io.BytesIO(raw))
    assert data == buf.getvalue()  # byte-identical: deterministic and readable by any tar
    assert any(n.startswith("papers/") and "/figures/" in n for n in st.sizes)  # T5 trees as their files


def test_part_size_limit_is_enforced(sample, tmp_path):
    rc, out, _ = run("export", "--index", sample, "--out", tmp_path / "b", "--tier", "T1", "--part-bytes", "100")
    assert rc == 2 and out["error"]["code"] == "usage" and "--part-bytes" in out["error"]["message"]
    rc, out, _ = run("export", "--index", sample, "--out", tmp_path / "b", "--tier", "T1",
                     "--part-bytes", str(T.PART_BYTES + 1))
    assert rc == 2 and out["error"]["code"] == "usage"
    rc, out, _ = run("export", "--index", sample, "--out", tmp_path / "b", "--tier", "T1", "--part-bytes", "1024")
    assert rc == 0 and len(out["parts"]) > 2 and max(p["bytes"] for p in out["parts"]) <= 1024
    assert all(p.stat().st_size <= 1024 for p in (tmp_path / "b").glob("bundle.tar.*"))
    # the importer refuses a bundle.json claiming parts above the 4 GB maximum
    b = json.loads((tmp_path / "b" / "bundle.json").read_text())
    b["part_bytes"] = T.PART_BYTES + 1
    _rewrite_json(tmp_path / "b", "bundle.json", b)
    rc, out, _ = run("pull", "--from-dir", tmp_path / "b", "--to", tmp_path / "c")
    assert rc == 2 and out["error"]["code"] == "bad_release"


def _rewrite_json(bundle: Path, name: str, obj) -> None:
    """Edit a bundle file and update its manifest line (as a careless hand would)."""
    raw = json.dumps(obj).encode()
    (bundle / name).write_bytes(raw)
    m = bundle / "MANIFEST.sha256"
    m.write_text("".join(f"{hashlib.sha256(raw).hexdigest()}  {name}\n" if ln.endswith(f"  {name}") else ln + "\n"
                         for ln in m.read_text().splitlines()))


def _flip(p: Path, at: int = 100) -> None:
    b = bytearray(p.read_bytes())
    b[at] ^= 1
    p.write_bytes(bytes(b))


@pytest.mark.parametrize("damage,code,rc_", [
    ("tampered", "not_verified", 1), ("truncated", "not_verified", 1), ("missing", "not_verified", 1),
    ("no_manifest", "not_verified", 1)])
def test_damaged_parts_are_refused_before_anything_is_written(bundle, tmp_path, damage, code, rc_):
    b = _copy_bundle(bundle, tmp_path / "b")
    part = b / "bundle.tar.0001"
    if damage == "tampered":
        _flip(part)
    elif damage == "truncated":
        part.write_bytes(part.read_bytes()[:-10])
    elif damage == "missing":
        part.unlink()
    else:
        (b / "MANIFEST.sha256").unlink()
    to = tmp_path / "c"
    rc, out, _ = run("pull", "--from-dir", b, "--to", to)
    assert rc == rc_ and out["error"]["code"] == code, out
    if damage != "no_manifest":
        assert out["error"]["bad"][0]["path"] == "bundle.tar.0001"
    assert not (to / "release.json").exists() and not (to / "pulled.json").exists()


def test_tampered_extra_is_refused(bundle, tmp_path):
    b = _copy_bundle(bundle, tmp_path / "b")
    (b / "extra" / "rerank-smoke.json").write_text('{"reference": {"x": 1}}')
    rc, out, _ = run("pull", "--from-dir", b, "--to", tmp_path / "c")
    assert rc == 1 and out["error"]["code"] == "not_verified"
    assert out["error"]["bad"][0]["path"] == "extra/rerank-smoke.json"


def test_stale_release_json_is_refused(sample, bundle, tmp_path):
    # a release.json edited after the export (it no longer hashes to its release_sha256)
    b = _copy_bundle(bundle, tmp_path / "b1")
    rel = json.loads((b / "release.json").read_text())
    rel["files"][0]["bytes"] += 1
    _rewrite_json(b, "release.json", rel)
    rc, out, _ = run("pull", "--from-dir", b, "--to", tmp_path / "c1")
    assert rc == 2 and out["error"]["code"] == "bad_release" and "release_sha256" in out["error"]["message"]
    # another (valid) release.json put in its place: not the release the parts were exported from
    b = _copy_bundle(bundle, tmp_path / "b2")
    rel = json.loads((b / "release.json").read_text())
    rel["build_id"] = "pilot-9"
    rel["release_sha256"] = release_sha256(rel)
    _rewrite_json(b, "release.json", rel)
    rc, out, _ = run("pull", "--from-dir", b, "--to", tmp_path / "c2")
    assert rc == 2 and out["error"]["code"] == "bad_release" and "stale" in out["error"]["message"]
    # a release.json replaced without its manifest line: stale as well
    b = _copy_bundle(bundle, tmp_path / "b3")
    (b / "release.json").write_text(json.dumps(release(sample)))
    rc, out, _ = run("pull", "--from-dir", b, "--to", tmp_path / "c3")
    assert rc == 2 and out["error"]["code"] == "bad_release"
    assert not (tmp_path / "c3" / "release.json").exists()


@pytest.mark.parametrize("name", ["../evil", "/etc/passwd", "extra/../x", "papers/x/paper.json", "-rf",
                                  "bundle.tar.1", "extra/.hidden"])
def test_hostile_manifest_names_are_refused(bundle, tmp_path, name):
    b = _copy_bundle(bundle, tmp_path / "b")
    with open(b / "MANIFEST.sha256", "a") as f:
        f.write(f"{'0' * 64}  {name}\n")
    rc, out, _ = run("pull", "--from-dir", b, "--to", tmp_path / "c")
    assert rc == 2 and out["error"]["code"] == "bad_release", out
    assert not (tmp_path / "c" / "release.json").exists()


@pytest.mark.parametrize("path", ["../evil", "/etc/passwd", "a/../../b", "release.json", "pulled.json"])
def test_hostile_release_entries_are_refused(bundle, tmp_path, path):
    b = _copy_bundle(bundle, tmp_path / "b")
    rel = json.loads((b / "release.json").read_text())
    rel["files"].append({"path": path, "bytes": 1, "sha256": "0" * 64, "tier": "T1"})
    rel["release_sha256"] = release_sha256(rel)
    _rewrite_json(b, "release.json", rel)
    rc, out, _ = run("pull", "--from-dir", b, "--to", tmp_path / "c")
    assert rc == 2 and out["error"]["code"] == "bad_release" and "unusable" in out["error"]["message"]


def test_hostile_tar_member_is_refused(sample, tmp_path):
    """Parts whose tar holds a name outside the bundle's entries (re-hashed so the manifest passes): bad_tar."""
    rc, out, _ = run("export", "--index", sample, "--out", tmp_path / "b", "--tier", "T1")
    assert rc == 0
    b = tmp_path / "b"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        data = b"x"
        ti = tarfile.TarInfo("../outside.txt")
        ti.size = 1
        tar.addfile(ti, io.BytesIO(data))
    raw = buf.getvalue()
    for p in b.glob("bundle.tar.*"):
        p.unlink()
    (b / "bundle.tar.0000").write_bytes(raw)
    meta = json.loads((b / "bundle.json").read_text())
    sha = hashlib.sha256(raw).hexdigest()
    meta.update(parts=[{"name": "bundle.tar.0000", "bytes": len(raw), "sha256": sha}], total_bytes=len(raw),
                part_bytes=max(len(raw), meta["part_bytes"]))
    (b / "bundle.json").write_text(json.dumps(meta))
    lines = [f"{hashlib.sha256((b / 'release.json').read_bytes()).hexdigest()}  release.json",
             f"{hashlib.sha256((b / 'bundle.json').read_bytes()).hexdigest()}  bundle.json", f"{sha}  bundle.tar.0000"]
    (b / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    rc, out, _ = run("pull", "--from-dir", b, "--to", tmp_path / "c")
    assert rc == 1 and out["error"]["code"] == "bad_tar"
    assert not (tmp_path / "outside.txt").exists()
    assert json.loads((tmp_path / "c" / "pulled.json").read_text())["tiers_present"] == []


def test_interrupted_import_leaves_no_tier_present_and_resumes(bundle, tmp_path, monkeypatch):
    to = tmp_path / "c"
    real = T._place
    calls = {"n": 0}

    def dies(to_, name, f):
        calls["n"] += 1
        if calls["n"] > 3:
            raise KeyboardInterrupt  # the operator's ^C, a full disk, a pulled cable
        return real(to_, name, f)

    monkeypatch.setattr(T, "_place", dies)
    with pytest.raises(KeyboardInterrupt):
        T.pull_from_dir(bundle, to, log=lambda s: None)
    pulled = json.loads((to / "pulled.json").read_text())
    assert pulled["state"] == "pulling" and pulled["tiers_present"] == []
    rc, out, _ = run("verify-release", "--index", to)
    assert rc == 1 and out["pulled_state"] == "pulling"
    monkeypatch.setattr(T, "_place", real)
    rc, out, _ = run("pull", "--from-dir", bundle, "--to", to)
    assert rc == 0 and out["members"]["kept"] == 3 and "T4" in out["tiers_present"]
    assert run("verify-release", "--index", to)[0] == 0


def test_mutable_files_are_never_overwritten_and_subsets_import(bundle, tmp_path):
    to = tmp_path / "c"
    rc, out, _ = run("pull", "--from-dir", bundle, "--to", to, "--tier", "T1")
    assert rc == 0 and out["tiers_present"] == ["T1"] and not (to / "corpus.sqlite").exists()
    mine = to / "state" / "lex.json"
    mine.write_text('{"local": "regress --update wrote this"}')
    rc, out, _ = run("pull", "--from-dir", bundle, "--to", to)
    assert rc == 0 and mine.read_text() == '{"local": "regress --update wrote this"}'
    rc, out, _ = run("pull", "--from-dir", bundle, "--to", tmp_path / "d", "--tier", "T5")
    assert rc == 2 and out["error"]["code"] == "usage" and "does not hold" in out["error"]["message"]
    rc, out, _ = run("pull", "--from-dir", bundle, "--to", tmp_path / "e", "--tier", "T3",
                     "--model", "qwen3-embedding-0.6b")
    assert rc == 0 and out["tiers_present"] == ["T3:qwen3-embedding-0.6b"]
    rc, out, _ = run("pull", "--from-dir", bundle, "--to", tmp_path / "f", "--bwlimit", "10")
    assert rc == 2 and out["error"]["code"] == "usage"


def test_import_target_checks_and_space(sample, bundle, tmp_path, monkeypatch):
    other = tmp_path / "other"
    other.mkdir()
    rel = release(sample)
    (other / "release.json").write_text(json.dumps({**rel, "build_id": "pilot-9", "release_sha256": "f" * 64}))
    rc, out, _ = run("pull", "--from-dir", bundle, "--to", other)
    assert rc == 2 and out["error"]["code"] == "other_build"
    junk = tmp_path / "junk"
    junk.mkdir()
    (junk / "notes.txt").write_text("x")
    rc, out, _ = run("pull", "--from-dir", bundle, "--to", junk)
    assert rc == 2 and out["error"]["code"] == "target_not_empty"
    monkeypatch.setattr(P, "free_bytes", lambda p: 1000)
    rc, out, _ = run("pull", "--from-dir", bundle, "--to", tmp_path / "c")
    assert rc == 2 and out["error"]["code"] == "no_space" and out["error"]["available"] == 1000
    rc, out, _ = run("pull", "--from-dir", tmp_path / "nowhere", "--to", tmp_path / "d")
    assert rc == 2 and out["error"]["code"] == "usage"


def test_export_refusals(tmp_path_factory, sample, tmp_path, monkeypatch):
    full = shared(tmp_path_factory, "full")
    rc, out, _ = run("export", "--index", full, "--out", tmp_path / "f")
    assert rc == 2 and out["error"]["code"] == "full_release" and FULL_STAYS in out["error"]["message"]
    assert not (tmp_path / "f").exists()
    rc, out, _ = run("export", "--index", full, "--out", tmp_path / "f", "--tier", "T1")
    assert rc == 0 and out["tier_keys"] == ["T1"]
    # a release that does not verify
    src = copy(sample, tmp_path / "src")
    _flip(src / "corpus.sqlite", 200)
    rc, out, _ = run("export", "--index", src, "--out", tmp_path / "o1")
    assert rc == 1 and out["error"]["code"] == "not_verified" and out["error"]["bad"][0]["path"] == "corpus.sqlite"
    # out inside the index; out holding something else; out holding another release's bundle; no space
    rc, out, _ = run("export", "--index", sample, "--out", sample / "bundle")
    assert rc == 2 and out["error"]["code"] == "usage" and not (sample / "bundle").exists()
    junk = tmp_path / "junk"
    junk.mkdir()
    (junk / "x.txt").write_text("x")
    rc, out, _ = run("export", "--index", sample, "--out", junk)
    assert rc == 2 and out["error"]["code"] == "target_not_empty"
    rc, out, _ = run("export", "--index", sample, "--out", tmp_path / "f", "--tier", "T1")
    assert rc == 2 and out["error"]["code"] == "other_build"
    monkeypatch.setattr(T, "free_bytes", lambda p: 1000)
    rc, out, _ = run("export", "--index", sample, "--out", tmp_path / "o2")
    assert rc == 2 and out["error"]["code"] == "no_space" and out["error"]["available"] == 1000
    rc, out, _ = run("export", "--index", sample, "--out", tmp_path / "o3", "--add", tmp_path / "missing.txt")
    assert rc == 2 and out["error"]["code"] == "usage"
    rc, out, _ = run("export", "--index", tmp_path / "noindex", "--out", tmp_path / "o4")
    assert rc == 3 and out["error"]["code"] == "not_found"


def test_export_resumes_keeping_intact_parts_by_hash(sample, tmp_path):
    out_dir = tmp_path / "b"
    args = ("export", "--index", sample, "--out", out_dir, "--tier", "T1", "--tier", "T2", "--part-bytes", "65536")
    rc, first, _ = run(*args)
    assert rc == 0 and first["written"] == len(first["parts"]) and first["kept"] == 0
    manifest = (out_dir / "MANIFEST.sha256").read_text()
    _flip(out_dir / "bundle.tar.0001")  # damaged on the way, and one part lost; an interrupted run left no manifest
    (out_dir / "bundle.tar.0002").unlink()
    (out_dir / "MANIFEST.sha256").unlink()
    (out_dir / ".bundle.tar.0003.tmp-99999").write_bytes(b"left by a killed run")
    rc, again, _ = run(*args)
    assert not (out_dir / ".bundle.tar.0003.tmp-99999").exists()
    assert rc == 0 and again["written"] == 2 and again["kept"] == len(first["parts"]) - 2 and again["resumed"]
    assert (out_dir / "MANIFEST.sha256").read_text() == manifest  # deterministic: the same bundle
    rc, out, _ = run("pull", "--from-dir", out_dir, "--to", tmp_path / "c")
    assert rc == 0 and out["tiers_present"] == ["T1", "T2"]


def test_no_ssh_or_rsync_is_called_by_the_offline_path(bundle, tmp_path, monkeypatch):
    def forbidden(argv):
        raise AssertionError(f"rsync / ssh called: {argv}")
    monkeypatch.setattr(P, "run_rsync", forbidden)
    import subprocess
    real = subprocess.run

    def no_ssh(argv, *a, **k):
        assert not (argv and str(argv[0]).endswith(("ssh", "rsync", "scp"))), argv
        return real(argv, *a, **k)
    monkeypatch.setattr(subprocess, "run", no_ssh)
    rc, out, _ = run("pull", "--from-dir", bundle, "--to", tmp_path / "c")
    assert rc == 0
