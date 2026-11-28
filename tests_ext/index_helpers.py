"""Fixture trees of ``<stem>.chandra`` directories and an in-process runner for ``paperparse-index``."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from corpus_helpers import make_doc, write_parse_dir


def sha(c: str) -> str:
    """A distinct 64-hex source sha256 whose ``paper_id`` (first 16) sorts by ``c``."""
    return (c * 16)[:16] + "0" * 48


def chandra(root: Path, stem: str, *, sha_: str, md: bool = True, doc: dict | None = None) -> Path:
    return write_parse_dir(Path(root) / f"{stem}.chandra", stem=stem, sha=sha_, md=md, doc=doc)


def mixed_tree(base: Path) -> tuple[list[Path], dict]:
    """8 directories over two roots (depth 1 and depth 3). Returns ``(roots, {stem: expected status})``."""
    r1, r2 = base / "root1", base / "root2"
    deep = r2 / "out" / "shard-30114"
    chandra(r1, "2401.00001", sha_=sha("1"))
    chandra(r1, "2401.00002v1", sha_=sha("2"))
    chandra(deep, "2401.00002v2", sha_=sha("3"))
    chandra(r1, "hep-th_9901001", sha_=sha("4"))
    bad = chandra(r1, "2401.00005", sha_=sha("5"))
    (bad / "2401.00005.json").write_text("{ not json", encoding="utf-8")
    chandra(deep, "2401.00006", sha_=sha("6"), md=False)
    chandra(deep, "2401.00007", sha_=sha("1"))  # byte-identical to 2401.00001 under another stem
    chandra(r2, "2401.00008", sha_=sha("8"))
    expected = {"2401.00001": "ok", "2401.00002v1": "dup_version", "2401.00002v2": "ok", "hep-th_9901001": "ok",
                "2401.00005": "bad_json", "2401.00006": "no_md", "2401.00007": "dup_sha", "2401.00008": "ok"}
    return [r1, r2], expected


def clean_tree(base: Path, n: int = 4, *, depth3: bool = True) -> Path:
    """``n`` (≤ 16) valid papers, half of them three levels deep."""
    root = base / "parsed"
    for i in range(n):
        where = root / "a" / "b" if depth3 and i % 2 else root
        chandra(where, f"2402.{i + 1:05d}", sha_=sha("0123456789abcdef"[i]))
    return root


def raising_doc() -> dict:
    """Passes the inventory (schema, sha256) but makes ``chunk_paper`` raise (a block without id)."""
    d = make_doc()
    d["blocks"] = [{"order": 0, "role": "paragraph", "md": "x"}]
    return d


def run(*args) -> tuple[int, dict, str]:
    """``paperparse-index`` in process: (exit code, the one JSON object, stderr)."""
    from paperparse_ext.index import cli

    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = cli.main([str(a) for a in args])
    return rc, json.loads(out.getvalue()), err.getvalue()


def init(index: Path, roots, *extra, rich: bool = False) -> dict:
    """``init``; ``rich=False`` (default) pins ``index.json: rich = false`` (``--no-rich``) for fixtures
    that do not run meta / identity / refs before chunk."""
    args = ["init", "--index", index]
    for r in roots if isinstance(roots, (list, tuple)) else [roots]:
        args += ["--parsed", r]
    rc, out, err = run(*args, "--workers", "1", *extra, *([] if rich else ["--no-rich"]))
    assert rc == 0, (out, err)
    return out


def write_snapshot(index: Path, path: Path | None = None) -> Path:
    """An arXiv snapshot file (JSON lines) for the kept inventory rows whose title and abstract equal
    the parsed ones, so ``meta --snapshot`` and ``identity`` pass offline. Returns its path."""
    from paperparse_ext.index.layout import Layout
    from paperparse_ext.index.stage_inventory import kept_rows
    from paperparse_ext.index.textmatch import parsed_title_abstract

    path = Path(path or Path(index).parent / f"{Path(index).name}-snapshot.jsonl")
    lines = []
    for r in kept_rows(Layout(index)):
        with open(r["json"], encoding="utf-8") as f:
            title, abstract = parsed_title_abstract(json.load(f))
        lines.append(json.dumps({"id": r["arxiv_id"], "title": title, "abstract": abstract, "authors": "Ada Lovelace",
                                 "authors_parsed": [["Lovelace", "Ada", ""]], "categories": "cs.CL",
                                 "doi": None, "journal-ref": None, "comments": None,
                                 "versions": [{"version": r["version"] or "v1",
                                               "created": "Mon, 1 Jan 2024 00:00:00 GMT"}],
                                 "update_date": "2024-01-01"}))
    path.write_text("".join(x + "\n" for x in lines), encoding="utf-8")
    return path


ALL_STAGES = ("inventory", "bundle", "meta", "identity", "refs", "chunk", "lex", "embed", "ann", "enrich", "benchsets",
              "cards", "bench")
FAKE_EMBED_URL = "http://fake-embed/v1"


def run_stage_offline(index: Path, stage: str, *extra) -> tuple[int, dict, str]:
    """``run <stage>``; ``meta`` reads a snapshot written from the inventory (no network); ``embed``
    uses the 0.6B arm against a fake endpoint (``embed_helpers``)."""
    if stage == "meta" and "--snapshot" not in extra and "--adopt" not in extra:
        extra = (*extra, "--snapshot", write_snapshot(index))
    if stage == "embed":
        from embed_helpers import FakeEndpoint, fake_embed_env

        if "--model" not in extra:
            extra = (*extra, "--model", "qwen3-embedding-0.6b", "--endpoint", FAKE_EMBED_URL)
        with fake_embed_env(FakeEndpoint(), Path(index).parent / "refvec-fake"):
            return run("run", stage, "--index", index, *extra)
    if stage == "cards" and "--model" not in extra:  # PKG-178: card vectors of the 0.6B arm, fake endpoint
        from embed_helpers import FakeEndpoint, fake_embed_env

        extra = (*extra, "--model", "qwen3-embedding-0.6b", "--endpoint", FAKE_EMBED_URL)
        with fake_embed_env(FakeEndpoint(), Path(index).parent / "refvec-fake"):
            return run("run", stage, "--index", index, *extra)
    if stage == "ann" and "--model" not in extra:  # PKG-174: the 0.6B arm's vectors; small: exact, no FAISS
        extra = (*extra, "--model", "qwen3-embedding-0.6b")
    if stage == "benchsets":  # PKG-180: the query-set builders' fake model (sets_helpers)
        from llm_helpers import URL, fake_llm
        from sets_helpers import fake

        if "--endpoint" not in extra:
            extra = (*extra, "--endpoint", URL)
        with fake_llm(fake()):
            return run("run", stage, "--index", index, *extra)
    if stage in ("enrich", "ctx"):  # PKG-177: a fake local chat endpoint (llm_helpers)
        from llm_helpers import URL, FakeChat, fake_llm

        if "--endpoint" not in extra:
            extra = (*extra, "--endpoint", URL)
        with fake_llm(FakeChat()):
            return run("run", stage, "--index", index, *extra)
    return run("run", stage, "--index", index, *extra)


def build(index: Path, roots, *extra, stages=ALL_STAGES, rich: bool = False) -> dict:
    init(index, roots, *extra, rich=rich)
    res = {}
    for s in stages:
        rc, out, err = run_stage_offline(index, s)
        # benchsets on a tiny fixture: G150 cannot be complete (gate fail, exit 1); "ran" makes that a warning
        assert rc == 0 or (s == "benchsets" and rc == 1 and out.get("gate") == "fail"), (s, out, err)
        res[s] = out
    return res


def die_in_worker(x):
    """For the process pool test: a worker that dies like an out-of-memory kill."""
    import os

    if x == 1:
        os._exit(9)
    return x
