"""PKG-20261127-185: the runbook's sequence end to end on the CPU with fakes (marker ``slow``).

6 fixture papers → ``init --config`` → ``plan`` → inventory … cards (fake embed endpoint, arXiv snapshot) → the
regression pack → ``release`` → ``pull`` into a second directory (rsync on local paths, faked) →
``verify-release`` → search on the pulled copy → ``export`` → a carried copy of the bundle → ``pull --from-dir``
(PKG-189: the same files and bytes as the SSH pull, no rsync) → ``regress --update`` then ``regress`` → the remote
wrapper (kept code; needs SSH, not used by the runbook) against a stub ``ssh`` that runs the command locally. No GPU,
no network, no model."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest
from index_helpers import clean_tree, run, run_stage_offline
from release_helpers import FakeRsync, corpus_cli

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]
MODEL = "qwen3-embedding-0.6b"
STAGES = ("inventory", "bundle", "meta", "identity", "refs", "chunk", "lex", "embed", "ann", "cards")


def _index_main(*args) -> tuple[int, dict, str]:
    """``python -m paperparse_ext.index`` in process: the dispatcher (plan / init --config) in front of the CLI."""
    from paperparse_ext.index import config
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = config.main([str(a) for a in args])
    return rc, json.loads(out.getvalue()), err.getvalue()


def _findbench(*args) -> tuple[int, dict]:
    from paperparse_ext.findbench import eval_cli
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = eval_cli.main([str(a) for a in args])
    return rc, json.loads(out.getvalue())


def _freeze_regress_pack(idx: Path) -> int:
    """The bench stage's regression pack, made directly: one query per paper (its title words), a BM25 and a dense
    variant, cached query vectors of the fake endpoint."""
    from embed_helpers import vec

    from paperparse_ext.corpus import models
    from paperparse_ext.corpus.db import open_db
    from paperparse_ext.findbench import regress as R
    from paperparse_ext.findbench.ladder import QVECS_DIR
    from paperparse_ext.findbench.run import QvecCache, check_variant_v3
    store = open_db(idx / "corpus.sqlite")
    try:
        rows = store.conn.execute("SELECT chunk_id, paper_id, text_embed FROM chunk WHERE kind = 'passage' "
                                  "ORDER BY chunk_id").fetchall()
    finally:
        store.close()
    seen, qs = set(), []
    for cid, pid, text in rows:
        if pid in seen:
            continue
        seen.add(pid)
        words = " ".join([w for w in (text or "").split() if w.isalpha()][:6]) or "widgets"
        qs.append({"qid": f"q{len(qs):03d}", "set": "qs-g", "_sets": ["qs-g", "core", "G-c"], "type": "T1",
                   "target": "passage", "query": words,
                   "gold": {"chunk_ids": [cid], "paper_ids": [pid], "sections": []},
                   "source": {"paper_ids": [pid]}})
    sp = models.spec(MODEL)
    cache = QvecCache(idx / QVECS_DIR)
    cache.add(MODEL, {cache.key_for(MODEL, q["query"]): vec(sp.query_text(q["query"], None), sp.out_dim) for q in qs})
    variants = [check_variant_v3({"name": "bm25", "mode": "bm25", "lists": ["chunk-bm25"]}),
                check_variant_v3({"name": "dense", "mode": "dense", "lists": ["chunk-dense"], "embedder": MODEL,
                                  "first_stage": "exact"})]
    R.freeze_pack(idx, qs, variants, n_wider=0)
    return len(qs)


def _remote_env(tmp: Path, corpus: Path) -> dict:
    """A checkout whose ``scripts/paperparse-corpus`` runs this repository's CLI, and a stub ``ssh`` that runs the
    wrapper's remote command in ``sh`` on this machine."""
    repo = tmp / "server-checkout"
    (repo / "scripts").mkdir(parents=True)
    shim = repo / "scripts" / "paperparse-corpus"
    shim.write_text(f"#!/bin/sh\nPYTHONPATH={ROOT / 'src'} exec {sys.executable} -m paperparse_ext.corpus \"$@\"\n")
    shim.chmod(0o755)
    bindir = tmp / "bin"
    bindir.mkdir()
    stub = bindir / "ssh"
    stub.write_text("#!/bin/sh\n# the last argument is the remote command line\nfor last; do :; done\n"
                    "exec sh -c \"$last\"\n")
    stub.chmod(0o755)
    return {"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp), "PAPERPARSE_REMOTE": "operator@server",
            "PAPERPARSE_REMOTE_REPO": str(repo), "PAPERPARSE_REMOTE_CORPUS": str(corpus),
            "OPENBLAS_NUM_THREADS": "1"}


def test_six_papers_from_inventory_to_a_pulled_sample_searched_locally_and_remotely(tmp_path, monkeypatch):
    from paperparse_ext.index import pull as P

    parsed = clean_tree(tmp_path, 6)
    idx = tmp_path / "server" / "index-sample"
    cfg_file = tmp_path / "e2e-config.json"
    cfg_file.write_text(json.dumps({"_comment": "the e2e build", "sample": 6, "rich": True,
                                    "embedders": [MODEL], "dense_kinds": ["paper", "passage", "table"],
                                    "ann": {"types": ["binary"]}}))

    rc, out, err = _index_main("init", "--index", idx, "--config", cfg_file, "--parsed", parsed, "--workers", "1")
    assert rc == 0, (out, err)
    cfg = json.loads((idx / "index.json").read_text())
    assert cfg["embedders"] == [MODEL] and cfg["sample"] == 6 and cfg["config_source"]["name"] == "e2e-config.json"

    rc, plan, err = _index_main("plan", "--index", idx, "--gpus", "1")
    assert rc == 0, (plan, err)
    planned = [r["stage"] for r in plan["stages"] if r["run"]]
    assert planned.index("inventory") < planned.index("chunk") < planned.index(f"embed {MODEL}") \
        < planned.index("release")
    assert plan["basis"].startswith("design")

    for s in STAGES:
        rc, out, err = run_stage_offline(idx, s)
        assert rc == 0, (s, out, err[-3000:])
    rc, plan, _ = _index_main("plan", "--index", idx, "--gpus", "1")
    assert rc == 0 and plan["basis"].startswith("census")
    assert next(r for r in plan["stages"] if r["stage"] == "chunk")["status"].startswith("done")
    assert next(r for r in plan["stages"] if r["stage"] == f"embed {MODEL}")["status"].startswith("done")

    assert _freeze_regress_pack(idx) == 6
    rc, out, err = run("run", "release", "--index", idx, "--allow-incomplete-sweeps")
    assert rc == 0, (out, err[-3000:])
    rc, out, err = run("verify-release", "--index", idx)
    assert rc == 0, (out, err)
    assert (idx / "release-files-sample.txt").is_file()

    # the laptop: pull through rsync on local paths, verify, search
    monkeypatch.setattr(P, "run_rsync", FakeRsync())
    laptop = tmp_path / "laptop" / "corpus-sample"
    rc, out, err = run("pull", "--from", f"operator@server:{idx}", "--to", laptop)
    assert rc == 0, (out, err)
    rc, out, _ = run("verify-release", "--index", laptop)
    assert rc == 0, out
    rc, res = corpus_cli("search", "widgets", "--corpus", laptop, "--mode", "bm25", "-k", "3")
    assert rc == 0 and res["hits"], res
    rc, res = corpus_cli("search", "widgets", "--corpus", laptop, "--mode", "bm25", "--target", "paper", "-k", "3")
    assert rc == 0 and res["hits"], res

    # the offline path of the runbook (PKG-189; no SSH): export on the server, carry the directory, import
    def no_rsync(argv):
        raise AssertionError(f"the offline path called rsync: {argv}")
    monkeypatch.setattr(P, "run_rsync", no_rsync)
    report = tmp_path / "server" / "reports-sample.tar.gz"
    report.write_bytes(b"the report archive")
    bundle = tmp_path / "server" / "out" / "transfer-s1"
    rc, out, err = run("export", "--index", idx, "--out", bundle, "--add", report, "--part-bytes", "1000000")
    assert rc == 0, (out, err)
    carried = tmp_path / "usb" / "transfer-s1"
    import shutil
    shutil.copytree(bundle, carried)
    offline = tmp_path / "laptop" / "corpus-sample-offline"
    rc, out, err = run("pull", "--from-dir", carried, "--to", offline)
    assert rc == 0, (out, err)
    assert out["extras"][0]["name"] == "reports-sample.tar.gz"

    def files(root):
        return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*"))
                if p.is_file() and p.name != "pulled.json"}
    assert files(offline) == files(laptop)  # the same files and bytes as the SSH pull
    rc, out, _ = run("verify-release", "--index", offline)
    assert rc == 0, out
    rc, res2 = corpus_cli("search", "widgets", "--corpus", offline, "--mode", "bm25", "--target", "paper", "-k", "3")
    assert rc == 0 and [h["paper_id"] for h in res2["hits"]] == [h["paper_id"] for h in res["hits"]]

    # the regression baseline of the sample, then a passing regress
    import paperparse_ext.corpus.embed as embed

    def no_embedder(*a, **k):  # the pack carries its query vectors
        raise AssertionError("regress asked for an embedder")
    monkeypatch.setattr(embed, "query_embedder", no_embedder)
    # latency is measured, not a fixture property: a loaded machine must not fail the p95 check of a 6-paper pack
    from paperparse_ext.findbench import regress as R
    monkeypatch.setattr(R, "MAX_P95_RISE", 1e9)
    rc, out = _findbench("regress", "--index", laptop)
    assert rc == 2, out  # no baseline yet: --update first, as the runbook says
    rc, out = _findbench("regress", "--index", laptop, "--update")
    assert rc == 0, out
    rc, out = _findbench("regress", "--index", laptop)
    assert rc == 0 and out["failures"] == [], out

    # remote search through the wrapper (stub ssh runs the remote command here, against the server's index)
    env = _remote_env(tmp_path, idx)
    r = subprocess.run(["bash", str(ROOT / "scripts" / "paperparse-corpus-remote"), "search", "widgets",
                        "--mode", "bm25", "--target", "paper", "-k", "3"],
                       capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, (r.stdout, r.stderr[-2000:])
    hits = json.loads(r.stdout)["hits"]
    assert hits
    rc, local = corpus_cli("search", "widgets", "--corpus", idx, "--mode", "bm25", "--target", "paper", "-k", "3")
    assert [h["paper_id"] for h in hits] == [h["paper_id"] for h in local["hits"]]
    assert not os.environ.get("PP_INDEX")
