"""PKG-20261127-170: S2 bundle — hard links, manifest, skip existing, accepted by corpus.bundle."""

from __future__ import annotations

import json
import os

from index_helpers import clean_tree, init, run

from paperparse_ext.corpus.bundle import BUNDLE_SCHEMA, bundle_dirs, file_sha256, rebuild
from paperparse_ext.index import stage_bundle


def _inv(idx):
    return [json.loads(x) for x in (idx / "inventory.jsonl").read_text().splitlines()]


def test_bundle_hard_links_and_corpus_compatibility(tmp_path):
    root = clean_tree(tmp_path, 4)
    idx = tmp_path / "idx"
    init(idx, root)
    assert run("run", "inventory", "--index", idx)[0] == 0
    rc, out, err = run("run", "bundle", "--index", idx)
    assert rc == 0, err
    assert out["numbers"]["bundles"] == 4 and out["numbers"]["link"]["hard"] == 4
    rows = _inv(idx)
    for r in rows:
        b = idx / "papers" / r["paper_id"]
        assert os.stat(b / "paper.json").st_ino == os.stat(r["json"]).st_ino
        assert os.stat(b / "paper.md").st_ino == os.stat(r["md"]).st_ino
        fig_src = os.path.join(os.path.dirname(r["json"]), "figures", "p001-b009.png")
        assert os.stat(b / "figures" / "p001-b009.png").st_ino == os.stat(fig_src).st_ino
        man = json.loads((b / "manifest.json").read_text())
        assert man["schema"] == BUNDLE_SCHEMA and man["paper_id"] == r["paper_id"]
        assert man["source_sha256"] == r["source_sha256"] and man["link"] == "hard"
        assert man["arxiv_id"] == r["arxiv_id"] and man["version"] is None
        assert man["title"] == "Synthetic Paper on Widgets" and man["n_pages"] == 4
        assert "base_url" not in man["pipeline"] and man["pipeline"]["version"] == "1.0.0"
        assert sorted(man["files"]) == ["paper.json", "paper.md"]
        assert man["files"]["paper.json"]["sha256"] == file_sha256(b / "paper.json")
        assert {"schema", "paper_id", "source_sha256", "title", "n_pages", "pipeline", "files"} <= set(man)
        assert "created" not in man  # no wall-clock value in a hashed file
    assert [d.name for d in bundle_dirs(idx)] == sorted(r["paper_id"] for r in rows)
    res = rebuild(idx)
    assert res["errors"] == [] and res["indexed"] == 4 and res["counts"]["paper"] == 4


def test_existing_bundle_is_skipped_and_group_recorded(tmp_path):
    root = clean_tree(tmp_path, 3)
    idx = tmp_path / "idx"
    init(idx, root, "--shard-papers", 2)
    run("run", "inventory", "--index", idx)
    rc, out, _ = run("run", "bundle", "--index", idx)
    assert rc == 0 and out["numbers"]["made_this_run"] == 3
    man = json.loads((idx / "state" / "bundle.json").read_text())
    assert sorted(man["shards"]) == ["bundle-0000", "bundle-0001"] and man["shards_total"] == 2
    pid = _inv(idx)[0]["paper_id"]
    m0 = (idx / "papers" / pid / "manifest.json").stat().st_mtime_ns
    # forget the group records: the bundles themselves are recognised and skipped
    man["shards"] = {}
    (idx / "state" / "bundle.json").write_text(json.dumps(man))
    rc, out, _ = run("run", "bundle", "--index", idx)
    assert rc == 0 and out["numbers"]["made_this_run"] == 0 and out["numbers"]["skipped_existing"] == 3
    assert (idx / "papers" / pid / "manifest.json").stat().st_mtime_ns == m0
    rc, out, _ = run("verify", "--index", idx, "--stage", "bundle")
    assert rc == 0 and out["shards_ok"] == 2


def test_symlinks_across_filesystems(tmp_path, monkeypatch):
    root = clean_tree(tmp_path, 2)
    idx = tmp_path / "idx"
    init(idx, root)
    run("run", "inventory", "--index", idx)
    monkeypatch.setattr(stage_bundle, "link_mode", lambda src, dest: "symlink")
    rc, out, _ = run("run", "bundle", "--index", idx)
    assert rc == 0 and out["numbers"]["link"]["symlink"] == 2
    for r in _inv(idx):
        p = idx / "papers" / r["paper_id"] / "paper.json"
        assert p.is_symlink() and os.path.samefile(p, r["json"])
    assert len(bundle_dirs(idx)) == 2
    run("run", "bundle", "--index", idx, "--redo")
    assert all(os.path.isfile(r["json"]) for r in _inv(idx))  # --redo removes links, never the parse output


def test_bundle_needs_a_passing_inventory(tmp_path):
    root = clean_tree(tmp_path, 1)
    idx = tmp_path / "idx"
    init(idx, root)
    rc, out, _ = run("run", "bundle", "--index", idx)
    assert rc == 2 and out["error"]["code"] == "needs" and out["error"]["missing"] == ["inventory"]


def test_refused_hard_link_falls_back_to_symlink(tmp_path, monkeypatch):
    import errno

    root = clean_tree(tmp_path, 1)
    idx = tmp_path / "idx"
    init(idx, root)
    run("run", "inventory", "--index", idx)

    def refuse(src, dst):
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(stage_bundle.os, "link", refuse)
    rc, out, _ = run("run", "bundle", "--index", idx)
    assert rc == 0 and out["numbers"]["link"] == {"hard": 0, "symlink": 1, "unreadable": 0}
    pid = _inv(idx)[0]["paper_id"]
    assert (idx / "papers" / pid / "paper.json").is_symlink()
    assert (idx / "papers" / pid / "figures" / "p001-b009.png").is_symlink()
