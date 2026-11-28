"""S6 ``chunk``: ``corpus.chunker.chunk_paper`` over every bundle, in shards, plus the census.

Shards are ``shard_papers`` consecutive kept inventory rows (sorted by ``paper_id``). Per shard a
worker writes ``chunks/shard-NNNN.jsonl.gz`` (one line per paper: the whole ``chunk_paper`` result,
canonical JSON; gzip with ``mtime=0`` and no file name, so equal input gives equal bytes),
``chunks/shard-NNNN.stats.json`` (the shard's census) and ``chunks/shard-NNNN.errors.jsonl``.
A paper whose chunking raises is recorded there and skipped; ``chunks/errors.jsonl`` is the
concatenation in shard order. A finished shard is never rewritten; ``--redo`` starts over.
The code hash covers this module and ``corpus/chunker.py``, so a changed chunker refuses to mix
old and new shards.

The census (report numbers) is what later stages plan with: papers, records by kind, records per
paper, estimated tokens, references, empty fields, bytes, projected sizes. ``reports/sample-papers.tsv``
lists 50 seeded papers for a human look.

Rich records (PKG-20261127-176) follow ``index.json: rich`` (``init`` writes ``true``, ``init --no-rich``
``false``; absent = off for older index directories; an object = ``corpus.chunker.RichConfig`` fields;
the effective values are hashed and echoed). With rich on the stage order is inventory → bundle →
meta → identity → refs → chunk → lex. ``rich.table_row`` needs BeautifulSoup (checked before the
run):
``section`` and ``table_row`` records and the ``context`` / ``text_forms`` fields go into the
paper's line. ``cite_context`` records belong to the **cited** paper, so the worker writes them to
``chunks/cite-shard-NNNN.jsonl.gz`` (one line per citing paper, ``{citing_paper_id, chunks}``, the
same gzip rules), listed in the manifest beside ``shard-NNNN``; the lex stage inserts them after
every paper. With ``rich.cite_context`` the stage needs a current ``refs`` (exit 2 otherwise): the
worker reads the paper's line from ``refs/shard-NNNN.jsonl.gz`` (same shard layout) and the cited
papers' titles from ``meta/arxiv-meta.jsonl`` (record headers); a kept paper with neither a refs line
nor a refs error is counted in ``refs_lines_missing`` (blocking, 0). Their inputs are hashed: the
refs paper shards and a digest of the ``{paper_id: title}`` pairs. The census counts every kind, the
contexts whose cited paper is a chunk error (the lex loader drops them: ``cite_context_dropped``),
the share of tables / figures with a mention context, the tables by header source
(``table_header``: thead / th / separator / inferred, and ``ambiguous`` tables that give no rows)
and ``projected.dense_rows_by_kind``; ``equation_share`` and ``projected.vectors_bytes`` count the
``index.json: dense_kinds`` records only. A table expanding to more than 200 000 cells is a
per-paper error.

``run chunk --variant NAME`` (``index.json: chunk_variants = {NAME: {max_tokens, split_tokens,
overlap}}``, ``corpus.chunker.ChunkConfig``) writes the chunk set ``chunks.<NAME>/`` and
``reports/sample-papers.<NAME>.tsv`` under the manifest ``chunk.<NAME>`` (the input of ``embed
--variant NAME``), with the same rich configuration.

The default chunk set ``chunks/`` is made with the adopted chunking (``index.json: sweeps_adopted.values``
``chunk.max_tokens`` / ``chunk.overlap`` through ``index.adopted``, PKG-20261128-188), built by the same
``ChunkConfig.from_dict`` call as a variant, so its shards equal those of the matching ``chunks.<NAME>/``. A
chunking other than ``ChunkConfig()`` enters the input hash under ``chunking`` (absent in the default case); the
report's params echo the effective chunking and ``chunking_source``.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import os
import re
from pathlib import Path

from ..corpus import chunker
from .layout import Layout, dumps_line, tmp_path, write_json_atomic, write_text_atomic
from .stage_inventory import id_line, kept_rows, sample_key
from .stages import (EXIT_USAGE, Check, Context, Stage, StageError, StageResult, file_sha256, load_manifest,
                     parallel, percentiles)

__all__ = ["STAGE", "CHUNKER_PATH", "chunk_shard", "census", "SAMPLE_PAPERS", "rich_config", "titles_digest",
           "CITE_PREFIX"]

NAME = "chunk"
ORDER = 60
NEEDS = ["bundle"]

CHUNKER_PATH = Path(chunker.__file__)
SAMPLE_PAPERS = 50
FIRST_PASSAGE_CHARS = 300
VECTOR_BYTES_PER_RECORD = 2048  # float16 × 1024, for the projection only
SQLITE_BODY_FACTOR = 3.2
GZIP_LEVEL = 6
MAX_ERROR_SHARE = 0.005
MAX_ZERO_PASSAGE_SHARE = 0.01
MAX_EMPTY_TITLE_SHARE = 0.02
MAX_EMPTY_ABSTRACT_SHARE = 0.05
CITE_PREFIX = "cite-"  # chunks/cite-shard-NNNN.jsonl.gz: the citation contexts written by shard NNNN's papers
META_FILE = "meta/arxiv-meta.jsonl"
REFS_DIR = "refs"
_VARIANT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
# ``sn`` names the ann sweep instance ``ann.<set>+sn`` (PKG-188): a chunk set ``<slug>+sn`` would collide with it
RESERVED_VARIANTS = ("sn",)
_PAPER_SHARD = re.compile(r"^shard-\d+$")


def rich_config(cfg: dict) -> "chunker.RichConfig":
    """The effective ``index.json: rich`` (ValueError on a bad value)."""
    return chunker.RichConfig.from_config(cfg.get("rich"))


_TITLES: dict = {}  # file sha256 -> {paper_id: title}; content-keyed, one per process


def _titles(path: Path, sha: str | None) -> dict:
    if not sha:
        return {}
    if sha not in _TITLES:
        out = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("found", True) and r.get("paper_id"):
                        out[r["paper_id"]] = " ".join((r.get("title") or "").split())
        _TITLES.clear()
        _TITLES[sha] = out
    return _TITLES[sha]


def titles_digest(root: Path) -> str | None:
    """sha256 over the sorted ``(paper_id, title)`` pairs of ``meta/arxiv-meta.jsonl`` (None without
    the file): what the ``cite_context`` headers depend on, not the file's other fields."""
    path = Path(root) / META_FILE
    if not path.is_file():
        return None
    t = _titles(path, file_sha256(path))
    h = hashlib.sha256()
    for pid in sorted(t):
        h.update(f"{pid}\t{t[pid]}\n".encode("utf-8"))
    return h.hexdigest()


def _refs_lines(root: Path, name: str, wanted: set) -> tuple[dict, set]:
    """``({paper_id: refs line}, {paper ids in refs errors})`` of the refs shard ``name``."""
    lines, errs = {}, set()
    p = Path(root) / REFS_DIR / f"{name}.jsonl.gz"
    if p.is_file():
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    if d.get("paper_id") in wanted:
                        lines[d["paper_id"]] = d
    ep = Path(root) / REFS_DIR / f"{name}.errors.jsonl"
    if ep.is_file():
        errs = {json.loads(x).get("paper_id") for x in ep.read_text(encoding="utf-8").splitlines() if x.strip()}
    return lines, errs


class _GzShard:
    """Streams lines into ``.<name>.tmp-<pid>`` (gzip, ``mtime=0``, no file name); ``_finish_gz``
    renames it into place. Equal input gives equal bytes."""

    def __init__(self, path: Path, level: int = GZIP_LEVEL):
        self.path = Path(path)
        self.tmp = tmp_path(self.path)
        self.raw = open(self.tmp, "wb")
        self.gz = gzip.GzipFile(filename="", mode="wb", fileobj=self.raw, mtime=0, compresslevel=level)

    def write(self, line: str) -> None:
        self.gz.write(line.encode("utf-8") + b"\n")

    def abort(self) -> None:
        for f in (self.gz, self.raw):
            try:
                f.close()
            except (OSError, ValueError):
                pass
        self.tmp.unlink(missing_ok=True)


def _finish_gz(shard: _GzShard) -> None:
    shard.gz.close()
    shard.raw.flush()
    os.fsync(shard.raw.fileno())
    shard.raw.close()
    os.replace(shard.tmp, shard.path)


def _clean(s: str) -> str:
    return " ".join((s or "").split())


def chunk_shard(args) -> dict:
    """Chunk one shard. ``args = (name, index_root, [(paper_id, id_line), …], seed[, opts])`` with
    ``opts = {out_dir, rich, chunking, titles_sha256}`` (absent: ``chunks/``, rich off, default
    chunking). Returns ``{name, sha256, n, errors[, cite_sha256, cite_n]}``. Runs in a worker process."""
    name, root, items, seed = args[:4]
    opts = args[4] if len(args) > 4 else {}
    L = Layout(root)
    cdir = Path(opts.get("out_dir") or L.chunks)
    rich = chunker.RichConfig(**opts["rich"]) if opts.get("rich") else chunker.RichConfig.off()
    chunking = chunker.ChunkConfig(**opts["chunking"]) if opts.get("chunking") else chunker.ChunkConfig()
    out = _GzShard(cdir / f"{name}.jsonl.gz")
    cites = _GzShard(cdir / f"{CITE_PREFIX}{name}.jsonl.gz") if rich.cite_context else None
    try:
        return _chunk_into(out, cites, name, L, cdir, items, seed, rich, chunking, opts.get("titles_sha256"))
    except BaseException:
        out.abort()
        if cites is not None:
            cites.abort()
        raise


def _chunk_into(out: "_GzShard", cites, name: str, L: Layout, cdir: Path, items, seed, rich, chunking,
                titles_sha) -> dict:
    gz = out.path
    kinds = (*chunker.BASE_KINDS, *rich.kinds())
    errors: list[dict] = []
    st = {"papers": 0, "errors": 0, "records": 0, "records_by_kind": {k: 0 for k in kinds},
          "tokens_by_kind": {k: 0 for k in kinds}, "records_per_paper": [], "references": 0,
          "zero_passage": 0, "empty_title": 0, "empty_abstract": 0, "body_bytes": 0, "text_embed_bytes": 0,
          "sample": []}
    if rich.any:
        st.update(tables=0, tables_with_context=0, figures=0, figures_with_context=0)
    if rich.table_row:
        st["table_header"] = {}
    refs_lines: dict = {}
    titles: dict = {}
    if rich.cite_context:
        refs_lines, refs_errs = _refs_lines(L.root, name, {pid for pid, _ in items})
        # cite_targets: {cited paper: [records, tokens, body bytes, text_embed bytes]} (exact loadable sums)
        st.update(cite_records=0, cite_targets={}, refs_lines_missing=0, refs_errors=0)
        titles = _titles(L.root / META_FILE, titles_sha)
    for pid, ident in items:
        ref = refs_lines.get(pid)
        try:
            with open(L.papers / pid / "paper.json", encoding="utf-8") as f:
                doc = json.load(f)
            kw = {}  # defaults: called exactly as before PKG-176
            if rich.any:
                kw.update(rich=rich, refs=ref, cited_titles=titles)
            if chunking != chunker.ChunkConfig():
                kw["chunking"] = chunking
            res = chunker.chunk_paper(doc, **kw)
            cite_recs = res.pop("cite_contexts", None) or []
            line = dumps_line(res)
            cite_line = dumps_line({"citing_paper_id": pid, "chunks": cite_recs}) if cite_recs else None
        except Exception as e:  # noqa: BLE001 - any per-paper failure is recorded, the shard goes on
            errors.append({"paper_id": pid, "id": ident, "shard": name, "error_type": type(e).__name__,
                           "message": str(e)[:500]})
            continue
        out.write(line)
        if rich.cite_context:
            if ref is None:
                st["refs_errors" if pid in refs_errs else "refs_lines_missing"] += 1
            if cite_line is not None:
                cites.write(cite_line)
            for c in cite_recs:
                st["cite_records"] += 1
                t = st["cite_targets"].setdefault(c["paper_id"], [0, 0, 0, 0])
                t[0] += 1
                t[1] += int(c.get("n_tokens_est") or 0)
                t[2] += len((c.get("body") or "").encode("utf-8"))
                t[3] += len((c.get("text_embed") or "").encode("utf-8"))
        ch = res["chunks"]
        st["papers"] += 1
        st["records"] += len(ch)
        st["records_per_paper"].append(len(ch))
        counts = {k: 0 for k in kinds}
        first = ""
        for c in ch:
            k = c["kind"]
            counts[k] = counts.get(k, 0) + 1
            st["records_by_kind"][k] = st["records_by_kind"].get(k, 0) + 1
            st["tokens_by_kind"][k] = st["tokens_by_kind"].get(k, 0) + int(c.get("n_tokens_est") or 0)
            st["body_bytes"] += len((c.get("body") or "").encode("utf-8"))
            st["text_embed_bytes"] += len((c.get("text_embed") or "").encode("utf-8"))
            if k == "passage" and not first:
                first = c.get("body") or ""
            if rich.any and k in ("table", "figure"):
                st[f"{k}s"] += 1
                st[f"{k}s_with_context"] += bool(c.get("context"))
        st["references"] += len(res["references"])
        for k, v in (res["stats"].get("table_header") or {}).items():
            st["table_header"][k] = st["table_header"].get(k, 0) + v
        paper = res["paper"]
        st["zero_passage"] += counts.get("passage", 0) == 0
        st["empty_title"] += not (paper.get("title") or "").strip()
        st["empty_abstract"] += not (paper.get("abstract") or "").strip()
        st["sample"].append({"key": sample_key(seed, pid), "arxiv_id": ident, "paper_id": pid,
                             "title": _clean(paper.get("title")), "first_passage": _clean(first)[:FIRST_PASSAGE_CHARS],
                             "counts": counts})
    st["errors"] = len(errors)
    st["sample"] = sorted(st["sample"], key=lambda r: r["key"])[:SAMPLE_PAPERS]
    write_text_atomic(cdir / f"{name}.errors.jsonl", "".join(dumps_line(e) + "\n" for e in errors))
    write_json_atomic(cdir / f"{name}.stats.json", st)
    res = {"name": name, "n": st["papers"], "errors": len(errors)}
    if cites is not None:
        _finish_gz(cites)
        res.update(cite_sha256=file_sha256(cites.path), cite_n=st["cite_records"])
    _finish_gz(out)
    res["sha256"] = file_sha256(gz)
    return res


def census(stats: list[dict], kept: int, *, kinds=chunker.BASE_KINDS, loadable: set | None = None,
           dense_kinds=chunker.BASE_KINDS) -> dict:
    """Sum the shard statistics into the report numbers. ``kinds``: the kinds of the run (base +
    enabled rich kinds); ``loadable``: paper ids that are chunked (kept and not a chunk error) — a
    citation context counts only when its cited paper is one of them; ``dense_kinds`` (``index.json``,
    default the base kinds): the denominators of ``equation_share`` and ``projected.vectors_bytes``."""
    tot = {"papers": 0, "errors": 0, "records": 0, "references": 0, "zero_passage": 0, "empty_title": 0,
           "empty_abstract": 0, "body_bytes": 0, "text_embed_bytes": 0}
    by_kind = {k: 0 for k in kinds}
    tok = {k: 0 for k in kinds}
    per_paper: list[int] = []
    rich = {k: 0 for k in ("tables", "tables_with_context", "figures", "figures_with_context", "cite_records",
                           "refs_lines_missing", "refs_errors")}
    targets: dict = {}
    headers: dict = {}
    for s in stats:
        for k in tot:
            tot[k] += s.get(k, 0)
        for k, v in s["records_by_kind"].items():
            by_kind[k] = by_kind.get(k, 0) + v
        for k, v in s["tokens_by_kind"].items():
            tok[k] = tok.get(k, 0) + v
        per_paper += s["records_per_paper"]
        for k in rich:
            rich[k] += s.get(k, 0)
        for t, v in (s.get("cite_targets") or {}).items():
            acc = targets.setdefault(t, [0, 0, 0, 0])
            for i in range(4):
                acc[i] += v[i]
        for k, v in (s.get("table_header") or {}).items():
            headers[k] = headers.get(k, 0) + v
    p = tot["papers"]
    cite_on = "cite_context" in kinds
    dropped = 0
    if cite_on:
        keep = [v for t, v in targets.items() if loadable is None or t in loadable]
        kept_cites = sum(v[0] for v in keep)
        dropped = rich["cite_records"] - kept_cites
        by_kind["cite_context"] = kept_cites
        tok["cite_context"] = sum(v[1] for v in keep)
        tot["records"] += kept_cites
        tot["body_bytes"] += sum(v[2] for v in keep)
        tot["text_embed_bytes"] += sum(v[3] for v in keep)

    def share(x, d):
        return round(x / d, 6) if d else 0.0

    n_dense = sum(by_kind.get(k, 0) for k in dense_kinds)
    extra: dict = {}
    if len(kinds) > len(chunker.BASE_KINDS) or rich["tables"] or rich["figures"]:
        extra["mention_context"] = {
            "tables": rich["tables"], "tables_with_context": rich["tables_with_context"],
            "table_share": share(rich["tables_with_context"], rich["tables"]),
            "figures": rich["figures"], "figures_with_context": rich["figures_with_context"],
            "figure_share": share(rich["figures_with_context"], rich["figures"])}
    if "table_row" in kinds:
        extra["table_header"] = headers  # tables by header source; ``ambiguous`` tables give no rows
    if cite_on:
        extra.update(cite_context_written=rich["cite_records"], cite_context_dropped=dropped,
                     cited_papers=sum(1 for t in targets if loadable is None or t in loadable),
                     refs_lines_missing=rich["refs_lines_missing"], refs_errors=rich["refs_errors"])
    return {**{
        "kept_rows": kept, "papers": p, "errors": tot["errors"],
        "records_total": tot["records"], "records_by_kind": by_kind,
        "records_per_paper": percentiles(per_paper),
        "tokens_total": sum(tok.values()), "tokens_by_kind": tok,
        "references": tot["references"],
        "zero_passage_papers": tot["zero_passage"], "empty_title": tot["empty_title"],
        "empty_abstract": tot["empty_abstract"],
        "equation_share": share(by_kind.get("equation", 0), n_dense),
        "body_bytes": tot["body_bytes"], "text_embed_bytes": tot["text_embed_bytes"],
        "projected": {"vectors_bytes": n_dense * VECTOR_BYTES_PER_RECORD,
                      "sqlite_bytes": int(SQLITE_BODY_FACTOR * tot["body_bytes"]),
                      **({"dense_rows_by_kind": dict(by_kind)} if len(kinds) > len(chunker.BASE_KINDS) else {})},
        "error_share": share(tot["errors"], tot["errors"] + p),
        "zero_passage_share": share(tot["zero_passage"], p),
        "empty_title_share": share(tot["empty_title"], p),
        "empty_abstract_share": share(tot["empty_abstract"], p),
    }, **extra}


def _valid(cfg: dict) -> bool:
    try:
        rich_config(cfg)
        return True
    except ValueError:
        return False


def _shards(rows: list[dict], size: int) -> list[tuple[str, list[tuple[str, str]]]]:
    items = [(r["paper_id"], id_line(r)) for r in rows]
    return [(f"shard-{i // size:04d}", items[i:i + size]) for i in range(0, len(items), size)]


class ChunkStage(Stage):
    name = NAME
    order = ORDER
    needs = NEEDS
    config_keys = ("shard_papers", "seed")
    formats = ("SHARD_FORMAT", "INVENTORY_FORMAT", "TABLE_GRID_FORMAT")
    variant: str | None = None
    chunking = chunker.ChunkConfig()

    def code_files(self):
        return super().code_files() + [CHUNKER_PATH]

    # --- configuration ------------------------------------------------------------------------

    @staticmethod
    def _rich(cfg: dict):
        try:
            return rich_config(cfg)
        except ValueError as e:
            raise StageError("usage", f"index.json {e}", EXIT_USAGE)

    def effective_chunking(self, cfg: dict) -> tuple["chunker.ChunkConfig", str]:
        """``(ChunkConfig, source)``: a variant's own, else the adopted one (``index.adopted``; exit 2 on a bad
        value), made by the same ``from_dict`` call as ``with_variant``."""
        if self.variant is not None:
            return self.chunking, "chunk_variants"
        from .adopted import build_settings
        try:
            s = build_settings(cfg)
        except ValueError as e:
            raise StageError("usage", f"index.json {e}", EXIT_USAGE)
        if s["source"]["chunking"] == "default":
            return chunker.ChunkConfig(), "default"
        return chunker.ChunkConfig.from_dict(dict(s["chunking"])), "sweeps_adopted"

    def validate_options(self, options: dict, cfg: dict) -> None:
        self.effective_chunking(cfg)
        if self._rich(cfg).table_row:  # preflight: table rows read HTML grids through BeautifulSoup
            try:
                import bs4  # noqa: F401
            except ImportError:
                raise StageError("usage", "rich.table_row needs beautifulsoup4 (pip install beautifulsoup4) or "
                                          "index.json rich.table_row = false", EXIT_USAGE)

    def config_needs(self, cfg: dict) -> list[str]:
        try:
            return ["refs"] if rich_config(cfg).cite_context else []
        except ValueError:
            return []

    def with_variant(self, variant: str, cfg: dict) -> "ChunkStage":
        vs = cfg.get("chunk_variants") or {}
        if not _VARIANT_RE.match(variant or ""):
            raise StageError("usage", f"bad variant name {variant!r} (lower case letters, digits, '-', '_')", EXIT_USAGE)
        if variant in RESERVED_VARIANTS:
            raise StageError("usage", f"chunk variant name {variant!r} is reserved (the ann sweep instance)", EXIT_USAGE)
        if variant not in vs or not isinstance(vs[variant], dict):
            raise StageError("usage", f"variant {variant!r} is not in index.json chunk_variants (known: {sorted(vs)})",
                             EXIT_USAGE)
        try:
            ck = chunker.ChunkConfig.from_dict(vs[variant])
        except (TypeError, ValueError) as e:
            raise StageError("usage", f"index.json chunk_variants.{variant}: {e}", EXIT_USAGE)
        st = copy.copy(self)
        st.name, st.variant_of, st.variant, st.chunking = f"{NAME}.{variant}", NAME, variant, ck
        return st

    def chunk_dir(self, L: Layout) -> Path:
        return L.chunks if self.variant is None else L.root / f"chunks.{self.variant}"

    def sample_tsv(self, L: Layout) -> Path:
        return L.reports / ("sample-papers.tsv" if self.variant is None else f"sample-papers.{self.variant}.tsv")

    def outputs(self, ctx):
        return [self.chunk_dir(ctx.layout), self.sample_tsv(ctx.layout)]

    def inputs(self, ctx):
        ins = super().inputs(ctx)
        rich = rich_config(ctx.cfg) if _valid(ctx.cfg) else None
        if rich is not None and rich.any:  # absent / off: exactly the inputs before PKG-176
            ins["rich"] = rich.as_dict()
        if rich is not None and rich.cite_context:
            man = load_manifest(ctx.layout, "refs") or {}
            ins["needs"]["refs"] = {k: {"sha256": v.get("sha256"), "n": v.get("n")}
                                    for k, v in sorted((man.get("shards") or {}).items()) if _PAPER_SHARD.match(k)}
            ins["cited_titles_sha256"] = titles_digest(ctx.root)
        if self.variant is not None:
            ins["variant"] = {"name": self.variant, "chunking": self.chunking.as_dict()}
        else:  # the adopted chunking: a key only when it is not ChunkConfig() (R2)
            try:
                ck, _ = self.effective_chunking(ctx.cfg)
                if ck != chunker.ChunkConfig():
                    ins["chunking"] = ck.as_dict()
            except StageError as e:
                ins["chunking"] = f"invalid: {e}"
        return ins

    def shard_sha256(self, ctx, name):
        p = self.chunk_dir(ctx.layout) / f"{name}.jsonl.gz"
        return file_sha256(p) if p.is_file() else None

    # --- run ----------------------------------------------------------------------------------

    def run(self, ctx: Context) -> StageResult:
        L: Layout = ctx.layout
        cdir = self.chunk_dir(L)
        cdir.mkdir(parents=True, exist_ok=True)
        rich = self._rich(ctx.cfg)
        kinds = (*chunker.BASE_KINDS, *rich.kinds())
        rows = kept_rows(ctx)
        seed = ctx.cfg.get("seed")
        shards = _shards(rows, int(ctx.cfg.get("shard_papers") or 1000))
        cite = rich.cite_context
        ctx.set_shards_total(len(shards) * (2 if cite else 1))  # a cite shard per paper shard

        def done(n):
            return (ctx.shard(n) and (cdir / f"{n}.jsonl.gz").is_file() and (cdir / f"{n}.stats.json").is_file()
                    and (not cite or (ctx.shard(CITE_PREFIX + n) and (cdir / f"{CITE_PREFIX}{n}.jsonl.gz").is_file())))

        todo = [(n, items) for n, items in shards if not done(n)]
        chunking, ck_src = self.effective_chunking(ctx.cfg)
        ctx.log(f"{len(rows)} papers in {len(shards)} shards; {len(todo)} to do"
                + (f" (variant {self.variant}: {chunking.as_dict()})" if self.variant else "")
                + (f" (chunking {chunking.as_dict()}, {ck_src})" if not self.variant and ck_src != "default" else "")
                + (f"; rich {rich.as_dict()}" if rich.any else ""))
        opts = {"out_dir": str(cdir), "rich": rich.as_dict() if rich.any else None,
                "chunking": chunking.as_dict(), "titles_sha256": None}
        if cite:
            mp = L.root / META_FILE
            opts["titles_sha256"] = file_sha256(mp) if mp.is_file() else None
            if opts["titles_sha256"] is None:
                ctx.log(f"warning: no {META_FILE}: cite_context records get empty headers")
        args = [(n, str(L.root), items, seed, opts) for n, items in todo]
        for _, res in parallel(chunk_shard, args, ctx.workers):
            if cite:
                ctx.record_shard(CITE_PREFIX + res["name"], res["cite_sha256"], res["cite_n"])
            ctx.record_shard(res["name"], res["sha256"], res["n"])
            ctx.log(f"{res['name']}: {res['n']} papers, {res['errors']} errors"
                    + (f", {res['cite_n']} citation contexts" if cite else ""))
        stats, errors = [], []
        for n, _ in shards:
            stats.append(json.loads((cdir / f"{n}.stats.json").read_text(encoding="utf-8")))
            ep = cdir / f"{n}.errors.jsonl"
            if ep.is_file():
                errors += [json.loads(x) for x in ep.read_text(encoding="utf-8").splitlines() if x.strip()]
        rel = cdir.relative_to(L.root).as_posix()
        write_text_atomic(cdir / "errors.jsonl", "".join(dumps_line(e) + "\n" for e in errors))
        err_ids = {e["paper_id"] for e in errors}
        nums = census(stats, len(rows), kinds=kinds, loadable={r["paper_id"] for r in rows} - err_ids if cite else None,
                      dense_kinds=tuple(ctx.cfg.get("dense_kinds") or chunker.BASE_KINDS))
        sample = sorted((s for st in stats for s in st["sample"]), key=lambda r: r["key"])[:SAMPLE_PAPERS]
        head = ["arxiv_id", "paper_id", "title", "first_passage"] + [f"n_{k}" for k in kinds]
        tsv = ["\t".join(head)] + ["\t".join([s["arxiv_id"], s["paper_id"], s["title"], s["first_passage"]]
                                            + [str(s["counts"].get(k, 0)) for k in kinds]) for s in sample]
        write_text_atomic(self.sample_tsv(L), "\n".join(tsv) + "\n")
        summary = (f"census: papers {nums['papers']}; records total {nums['records_total']}; tokens total "
                   f"{nums['tokens_total']}; equation share {nums['equation_share']}; errors {nums['errors']}")
        if len(kinds) > len(chunker.BASE_KINDS):
            by = nums["records_by_kind"]
            summary += "\n" + "\n".join(f"census {k}: {by.get(k, 0)}" for k in chunker.RICH_KINDS if k in kinds)
            summary += ("\nprojected dense rows per kind: "
                        + ", ".join(f"{k} {v}" for k, v in nums["projected"]["dense_rows_by_kind"].items()))
            if "table_row" in kinds:
                summary += f"\ntable_row total {by.get('table_row', 0)}"
        if "table_header" in nums:
            summary += "\ntable rows by header source: " + ", ".join(
                f"{k} {v}" for k, v in nums["table_header"].items())
        if "mention_context" in nums:
            mc = nums["mention_context"]
            summary += (f"\nmention context: tables {mc['tables_with_context']} / {mc['tables']}, figures "
                        f"{mc['figures_with_context']} / {mc['figures']}")
        if cite:
            summary += (f"\ncitation contexts: {nums['records_by_kind']['cite_context']} under "
                        f"{nums['cited_papers']} cited papers ({nums['cite_context_dropped']} dropped: cited paper "
                        f"is a chunk error)")
        params = {"shard_papers": ctx.cfg.get("shard_papers"), "seed": seed, "workers": ctx.workers,
                  "equation_dense": {"value": ctx.cfg.get("equation_dense"), "status": "unused"},
                  "chunker_sha256": file_sha256(CHUNKER_PATH)}
        params.update(rich=rich.as_dict(), variant=self.variant, chunking=chunking.as_dict(), chunking_source=ck_src,
                      chunk_dir=rel)
        return StageResult(numbers=nums, examples=errors, summary=summary, errors_file=f"{rel}/errors.jsonl",
                           params=params)

    def checks(self, ctx: Context) -> list[Check]:
        n = ctx.result.numbers
        g = ctx.gate
        refs = [Check("refs_lines_missing", n["refs_lines_missing"], 0, "==")] if "refs_lines_missing" in n else []
        return refs + [Check("error_share", n["error_share"], g("error_share", MAX_ERROR_SHARE), "<="),
                Check("zero_passage_share", n["zero_passage_share"], g("zero_passage_share", MAX_ZERO_PASSAGE_SHARE),
                      "<="),
                Check("empty_title_share", n["empty_title_share"], g("empty_title_share", MAX_EMPTY_TITLE_SHARE), "<="),
                Check("empty_abstract_share", n["empty_abstract_share"],
                      g("empty_abstract_share", MAX_EMPTY_ABSTRACT_SHARE), "<="),
                # every kept paper is either chunked or listed as an error
                Check("coverage_missing", n["kept_rows"] - n["papers"] - n["errors"], g("coverage_missing", 0), "==")]


STAGE = ChunkStage()
