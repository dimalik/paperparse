"""PKG-20261127-170: S1 inventory — discovery depth, statuses, ids.txt, valid_share, seeded sample."""

from __future__ import annotations

import json

from corpus_helpers import make_doc
from index_helpers import chandra, clean_tree, init, mixed_tree, run, sha

from paperparse_ext.index.stage_inventory import find_chandra_dirs, stem_arxiv


def rows(idx):
    return [json.loads(x) for x in (idx / "inventory.jsonl").read_text().splitlines()]


def test_stem_arxiv_forms():
    assert stem_arxiv("2401.01234") == ("2401.01234", None)
    assert stem_arxiv("2401.01234v2") == ("2401.01234", "v2")
    assert stem_arxiv("hep-th_9901001") == ("hep-th/9901001", None)
    assert stem_arxiv("hep-th9901001") == ("hep-th/9901001", None)
    assert stem_arxiv("math.AG_0101001v3") == ("math.ag/0101001", "v3")
    assert stem_arxiv("belov2026-trion") == (None, None)


def test_find_depth_one_to_three_only(tmp_path):
    for p in ("a.chandra", "x/b.chandra", "x/y/c.chandra", "x/y/z/d.chandra", "a.chandra/inner.chandra"):
        (tmp_path / p).mkdir(parents=True)
    got = [p.relative_to(tmp_path).as_posix() for p in find_chandra_dirs(tmp_path)]
    assert got == ["a.chandra", "x/b.chandra", "x/y/c.chandra"]


def test_inventory_statuses_ids_and_valid_share(tmp_path):
    roots, expected = mixed_tree(tmp_path)
    idx = tmp_path / "idx"
    init(idx, roots, "--expected", 4)
    rc, out, err = run("run", "inventory", "--index", idx)
    assert rc == 1, err  # valid_share (4 ok + 1 dup_version + 1 dup_sha) / 8 < 0.99
    got = {r["stem"]: r["status"] for r in rows(idx)}
    assert got == expected
    r = rows(idx)
    assert [x["paper_id"] or "" for x in r] == sorted(x["paper_id"] or "" for x in r)
    old = next(x for x in r if x["stem"] == "hep-th_9901001")
    assert old["arxiv_id"] == "hep-th/9901001" and old["keep"] and old["figures"] is True
    assert old["n_pages"] == 4 and old["pipeline_version"] == "1.0.0" and old["md"].endswith(".md")
    assert (idx / "ids.txt").read_text().splitlines() == ["2401.00001", "2401.00002v2", "hep-th/9901001",
                                                          "2401.00008"]
    checks = {c["name"]: c for c in out["checks"]}
    assert checks["valid_share"]["value"] == 0.75 and not checks["valid_share"]["ok"]
    assert checks["stamp_mismatch_share"]["value"] == 0.0 and checks["stamp_mismatch_share"]["ok"]
    assert out["numbers"]["valid"] == 6
    assert out["numbers"]["shares"] == {"dup_version": 0.125, "dup_sha": 0.125, "stamp_mismatch": 0.0}
    assert checks["count_vs_expected"]["value"] == 0.0 and checks["count_vs_expected"]["ok"]
    assert out["numbers"]["directories"] == 8 and out["numbers"]["by_status"]["ok"] == 4
    assert out["gate"] == "fail" and "stop" in out["next"]
    md = (idx / "reports" / "inventory.md").read_text()
    assert "valid_share ≥ 0.99: FAIL" in md and "count: directories 8; unique papers 4; ok 4" in md


def test_stamp_mismatch_kept_and_bad_stem_excluded(tmp_path):
    root = tmp_path / "p"
    d = make_doc()
    d["blocks"].append({"id": "p000-b099", "page": 0, "role": "page_header", "order": None,
                        "text": "arXiv:2501.99999v1 [cs.CL] 1 Jan 2025", "md": ""})
    chandra(root, "2401.00001", sha_=sha("1"), doc=d)
    chandra(root, "notanid", sha_=sha("2"))
    idx = tmp_path / "idx"
    init(idx, root)
    run("run", "inventory", "--index", idx)
    got = {r["stem"]: (r["status"], r["stamp_arxiv"], r["keep"]) for r in rows(idx)}
    assert got == {"2401.00001": ("stamp_mismatch", "2501.99999", True), "notanid": ("bad_stem", None, False)}
    assert (idx / "ids.txt").read_text() == "2401.00001\n"


def _stamped(stamp: str) -> dict:
    d = make_doc()
    d["blocks"].append({"id": "p000-b099", "page": 0, "role": "page_header", "order": None,
                        "text": f"arXiv:{stamp} [cs.CL] 1 Jan 2025", "md": ""})
    return d


def test_duplicates_and_kept_stamp_mismatch_count_as_valid(tmp_path):
    root = tmp_path / "p"
    for i in range(20):
        chandra(root, f"2403.{i + 1:05d}", sha_=f"{i:016x}" + "0" * 48)
    chandra(root, "2403.00001v2", sha_="f" * 64)          # dup_version of 2403.00001 (no version = v0)
    chandra(root, "2403.00099", sha_=f"{1:016x}" + "0" * 48)  # same content as 2403.00002: dup_sha
    chandra(root, "2403.00050", sha_="e" * 64, doc=_stamped("2501.99999"))  # stamp_mismatch, kept
    idx = tmp_path / "idx"
    init(idx, root, "--sample", 5)
    rc, out, err = run("run", "inventory", "--index", idx)
    assert rc == 0, err
    n = out["numbers"]
    assert n["directories"] == 23 and n["valid"] == 23 and n["valid_share"] == 1.0 and n["kept"] == 5
    assert n["by_status"]["dup_version"] == 1 and n["by_status"]["dup_sha"] == 1
    assert n["by_status"]["stamp_mismatch"] == 1
    assert n["shares"] == {"dup_version": round(1 / 23, 6), "dup_sha": round(1 / 23, 6),
                           "stamp_mismatch": round(1 / 23, 6)}
    c = {c["name"]: c for c in out["checks"]}
    assert c["valid_share"]["ok"] and c["stamp_mismatch_share"]["ok"]
    md = (idx / "reports" / "inventory.md").read_text()
    assert "stamp_mismatch_share ≤ 0.05: ok" in md and "dup_version 1; dup_sha (same content) 1" in md


def test_stamp_mismatch_share_above_five_percent_fails(tmp_path):
    root = tmp_path / "p"
    for i in range(18):
        chandra(root, f"2404.{i + 1:05d}", sha_=f"{i:016x}" + "0" * 48)
    for i in range(2):  # 2 / 20 = 10 % stamped with another id
        chandra(root, f"2404.{i + 50:05d}", sha_=f"{i + 100:016x}" + "0" * 48, doc=_stamped(f"2501.{i + 1:05d}"))
    idx = tmp_path / "idx"
    init(idx, root)
    rc, out, _ = run("run", "inventory", "--index", idx)
    c = {c["name"]: c for c in out["checks"]}
    assert rc == 1 and out["gate"] == "fail"
    assert c["valid_share"]["value"] == 1.0 and c["valid_share"]["ok"]
    assert c["stamp_mismatch_share"]["value"] == 0.1 and not c["stamp_mismatch_share"]["ok"]
    assert "stamp_mismatch_share ≤ 0.05: FAIL" in (idx / "reports" / "inventory.md").read_text()


def test_count_check_fails_beyond_one_percent(tmp_path):
    root = clean_tree(tmp_path, 4)
    idx = tmp_path / "idx"
    init(idx, root, "--expected", 5)
    rc, out, _ = run("run", "inventory", "--index", idx)
    c = {c["name"]: c for c in out["checks"]}
    assert rc == 1 and c["valid_share"]["ok"] and c["count_vs_expected"]["value"] == 0.2


def test_sample_is_seeded_and_independent_of_workers(tmp_path):
    root = clean_tree(tmp_path, 9)
    kept = []
    for i, w in enumerate((1, 2, 3, 1)):
        idx = tmp_path / f"idx{i}"
        rc, _, _ = run("init", "--index", idx, "--parsed", root, "--sample", 3, "--workers", w)
        assert rc == 0
        rc, out, err = run("run", "inventory", "--index", idx)
        assert rc == 0, err
        kept.append([r["paper_id"] for r in rows(idx) if r["keep"]])
        assert out["numbers"]["kept"] == 3 and out["numbers"]["directories"] == 9
        assert (idx / "inventory.jsonl").read_bytes() == (tmp_path / "idx0" / "inventory.jsonl").read_bytes()
    assert all(k == kept[0] for k in kept) and len(kept[0]) == 3
    idx = tmp_path / "other-seed"
    run("init", "--index", idx, "--parsed", root, "--sample", 3, "--seed", 7, "--workers", 1)
    run("run", "inventory", "--index", idx)
    assert [r["paper_id"] for r in rows(idx) if r["keep"]] != kept[0]  # a different seed draws differently


def test_second_run_does_nothing_and_redo_rescans(tmp_path):
    root = clean_tree(tmp_path, 2)
    idx = tmp_path / "idx"
    init(idx, root)
    assert run("run", "inventory", "--index", idx)[0] == 0
    st = (idx / "inventory.jsonl").stat()
    chandra(root, "2402.00099", sha_=sha("f"))
    rc, out, _ = run("run", "inventory", "--index", idx)
    assert rc == 0 and out["numbers"]["directories"] == 2
    assert (idx / "inventory.jsonl").stat().st_mtime_ns == st.st_mtime_ns
    rc, out, _ = run("run", "inventory", "--index", idx, "--redo")
    assert rc == 0 and out["numbers"]["directories"] == 3
