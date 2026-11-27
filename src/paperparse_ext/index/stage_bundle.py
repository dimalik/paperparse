"""S2 ``bundle``: one ``papers/<paper_id>/`` per kept inventory row, without copying.

``paper.json``, ``paper.md`` and every file under ``figures/`` are hard links to the parse output
when the parse output and the index directory are on one filesystem (``st_dev``), else symbolic
links (also when the kernel refuses a hard link, e.g. protected hard links to another user's files). ``manifest.json`` carries the keys of ``corpus.bundle._manifest`` (``files`` lists only
``paper.json`` and ``paper.md``) plus ``link``, ``arxiv_id`` and ``version``; ``created`` is the
build's ``index.json`` creation time, so a rebuilt bundle is byte-identical. A bundle that exists
with the same ``source_sha256`` is skipped. Because of the hard links the parse output must not be
edited in place afterwards.

Progress is recorded per group of ``shard_papers`` rows (``bundle-NNNN``); a group's digest is
the sha256 over its papers' ``paper_id`` and ``manifest.json`` hashes.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
from pathlib import Path

from ..corpus.bundle import BUNDLE_SCHEMA, file_sha256
from .layout import Layout, tmp_path
from .stage_inventory import kept_rows
from .stages import Check, Context, Stage, StageResult, parallel

__all__ = ["STAGE", "make_bundle", "link_mode", "group_digest"]


def link_mode(src: Path, dest_dir: Path) -> str:
    return "hard" if os.stat(src).st_dev == os.stat(dest_dir).st_dev else "symlink"


def _link(src: Path, dst: Path, mode: str) -> None:
    if mode == "hard":
        os.link(src, dst)
    else:
        os.symlink(os.path.abspath(src), dst)


def _populate(tmp: Path, src_json: Path, src_md: Path, mode: str) -> None:
    _link(src_json, tmp / "paper.json", mode)
    _link(src_md, tmp / "paper.md", mode)
    figs = src_json.parent / "figures"
    if figs.is_dir():
        for f in sorted(figs.rglob("*")):
            if f.is_file():
                out = tmp / "figures" / f.relative_to(figs)
                out.parent.mkdir(parents=True, exist_ok=True)
                _link(f, out, mode)


def _title(doc: dict) -> str:
    """The text of the first flow block with role ``title`` (the rule of ``corpus.chunker``)."""
    flow = sorted((b for b in doc.get("blocks") or [] if isinstance(b, dict) and b.get("order") is not None
                   and not b.get("merged_into")), key=lambda b: b["order"])
    return next((b.get("text") or "" for b in flow if b.get("role") == "title"), "")


def _read_manifest(bundle: Path) -> dict | None:
    try:
        d = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def make_bundle(papers: Path, row: dict, created: str) -> str:
    """Create or confirm ``papers/<paper_id>``. Returns ``"made" | "kept"``."""
    pid = row["paper_id"]
    dest = papers / pid
    man = _read_manifest(dest)
    if man and man.get("source_sha256") == row["source_sha256"] and (dest / "paper.json").is_file():
        return "kept"
    src_json, src_md = Path(row["json"]), Path(row["md"])
    mode = link_mode(src_json, papers)
    tmp = tmp_path(dest)
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    try:
        try:
            _populate(tmp, src_json, src_md, mode)
        except OSError as e:  # e.g. protected hard links (files owned by another user): fall back
            if mode != "hard" or e.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.EMLINK):
                raise
            shutil.rmtree(tmp)
            tmp.mkdir()
            mode = "symlink"
            _populate(tmp, src_json, src_md, mode)
        with open(src_json, encoding="utf-8") as f:
            doc = json.load(f)
        src = doc.get("source") or {}
        pages = doc.get("pages")
        files = {n: {"sha256": file_sha256(tmp / n), "bytes": (tmp / n).stat().st_size}
                 for n in ("paper.json", "paper.md")}
        pipeline = {k: v for k, v in (doc.get("pipeline") or {}).items() if k != "base_url"}
        manifest = {"schema": BUNDLE_SCHEMA, "paper_id": pid, "source_sha256": row["source_sha256"],
                    "title": _title(doc),
                    "n_pages": src.get("page_count") or (len(pages) if isinstance(pages, list) else pages),
                    "pipeline": pipeline, "files": files, "created": created, "link": mode,
                    "arxiv_id": row["arxiv_id"], "version": row["version"]}
        (tmp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                                           encoding="utf-8")
        old = None
        if dest.exists():
            old = dest.with_name(f".{pid}.old.tmp-{os.getpid()}")
            dest.rename(old)
        tmp.rename(dest)
        if old is not None:
            shutil.rmtree(old, ignore_errors=True)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return "made"


def group_digest(papers: Path, pids: list[str]) -> str:
    h = hashlib.sha256()
    for pid in pids:
        m = papers / pid / "manifest.json"
        h.update(f"{pid} {file_sha256(m) if m.is_file() else '-'}\n".encode())
    return h.hexdigest()


def _do_group(args) -> dict:
    name, papers, rows, created = args
    papers = Path(papers)
    out = {"name": name, "made": 0, "kept": 0}
    for r in rows:
        out[make_bundle(papers, r, created)] += 1
    return out


def _groups(rows: list[dict], size: int) -> list[tuple[str, list[dict]]]:
    return [(f"bundle-{i // size:04d}", rows[i:i + size]) for i in range(0, len(rows), size)]


class BundleStage(Stage):
    name = "bundle"
    order = 20
    needs = ["inventory"]
    config_keys = ("shard_papers", "created")

    def outputs(self, ctx):
        return [ctx.layout.papers]

    def shard_sha256(self, ctx, name):
        rows = kept_rows(ctx)
        for g, grp in _groups(rows, int(ctx.cfg.get("shard_papers") or 1000)):
            if g == name:
                return group_digest(ctx.layout.papers, [r["paper_id"] for r in grp])
        return None

    def run(self, ctx: Context) -> StageResult:
        L: Layout = ctx.layout
        L.papers.mkdir(parents=True, exist_ok=True)
        rows = kept_rows(ctx)
        groups = _groups(rows, int(ctx.cfg.get("shard_papers") or 1000))
        ctx.set_shards_total(len(groups))
        todo = [(g, grp) for g, grp in groups if not ctx.shard(g)]
        ctx.log(f"{len(rows)} kept rows; {len(groups)} groups; {len(todo)} to do")
        made = kept = 0
        by_name = dict(todo)
        args = [(g, str(L.papers), grp, ctx.cfg.get("created") or "") for g, grp in todo]
        for _, res in parallel(_do_group, args, ctx.workers):
            g = res["name"]
            made += res["made"]
            kept += res["kept"]
            ctx.record_shard(g, group_digest(L.papers, [r["paper_id"] for r in by_name[g]]), len(by_name[g]))
            ctx.log(f"{g}: {res['made']} made, {res['kept']} kept")
        present, modes = 0, {"hard": 0, "symlink": 0, "unreadable": 0}
        examples = []
        for r in rows:
            b = L.papers / r["paper_id"]
            man = _read_manifest(b)
            if man and (b / "paper.json").is_file() and man.get("source_sha256") == r["source_sha256"]:
                present += 1
                modes[man.get("link", "unreadable")] = modes.get(man.get("link", "unreadable"), 0) + 1
            elif len(examples) < 50:
                examples.append({"paper_id": r["paper_id"], "arxiv_id": r["arxiv_id"], "problem": "bundle missing"})
        keep = {r["paper_id"] for r in rows}
        stale = sum(1 for d in L.papers.iterdir() if d.is_dir() and not d.name.startswith(".") and d.name not in keep)
        nums = {"kept_rows": len(rows), "bundles": present, "made_this_run": made, "skipped_existing": kept,
                "link": modes, "stale_bundles": stale}
        return StageResult(numbers=nums, examples=examples,
                           summary=f"count: bundles {present} of {len(rows)} kept rows; links {modes}",
                           params={"shard_papers": ctx.cfg.get("shard_papers"), "workers": ctx.workers})

    def checks(self, ctx: Context) -> list[Check]:
        n = ctx.result.numbers
        return [Check("bundles_missing", n["kept_rows"] - n["bundles"], 0, "==")]


STAGE = BundleStage()
