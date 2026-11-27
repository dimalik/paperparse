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
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

from ..corpus import chunker
from .layout import Layout, dumps_line, tmp_path, write_json_atomic, write_text_atomic
from . import stage_inventory as _stage_inventory
from .stage_inventory import id_line, kept_rows, sample_key
from .stages import Check, Context, Stage, StageResult, file_sha256, parallel, percentiles

__all__ = ["STAGE", "CHUNKER_PATH", "chunk_shard", "census", "SAMPLE_PAPERS"]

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
    """Chunk one shard. ``args = (name, index_root, [(paper_id, id_line), …], seed)``. Returns
    ``{name, sha256, n, errors}``. Runs in a worker process."""
    name, root, items, seed = args
    L = Layout(root)
    gz = L.chunks / f"{name}.jsonl.gz"
    out = _GzShard(gz)
    try:
        return _chunk_into(out, name, L, items, seed)
    except BaseException:
        out.abort()
        raise


def _chunk_into(out: "_GzShard", name: str, L: Layout, items, seed) -> dict:
    gz = out.path
    errors: list[dict] = []
    st = {"papers": 0, "errors": 0, "records": 0, "records_by_kind": {k: 0 for k in chunker.KINDS},
          "tokens_by_kind": {k: 0 for k in chunker.KINDS}, "records_per_paper": [], "references": 0,
          "zero_passage": 0, "empty_title": 0, "empty_abstract": 0, "body_bytes": 0, "text_embed_bytes": 0,
          "sample": []}
    for pid, ident in items:
        try:
            with open(L.papers / pid / "paper.json", encoding="utf-8") as f:
                doc = json.load(f)
            res = chunker.chunk_paper(doc)
            line = dumps_line(res)
        except Exception as e:  # noqa: BLE001 - any per-paper failure is recorded, the shard goes on
            errors.append({"paper_id": pid, "id": ident, "shard": name, "error_type": type(e).__name__,
                           "message": str(e)[:500]})
            continue
        out.write(line)
        ch = res["chunks"]
        st["papers"] += 1
        st["records"] += len(ch)
        st["records_per_paper"].append(len(ch))
        counts = {k: 0 for k in chunker.KINDS}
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
        st["references"] += len(res["references"])
        paper = res["paper"]
        st["zero_passage"] += counts.get("passage", 0) == 0
        st["empty_title"] += not (paper.get("title") or "").strip()
        st["empty_abstract"] += not (paper.get("abstract") or "").strip()
        st["sample"].append({"key": sample_key(seed, pid), "arxiv_id": ident, "paper_id": pid,
                             "title": _clean(paper.get("title")), "first_passage": _clean(first)[:FIRST_PASSAGE_CHARS],
                             "counts": counts})
    st["errors"] = len(errors)
    st["sample"] = sorted(st["sample"], key=lambda r: r["key"])[:SAMPLE_PAPERS]
    write_text_atomic(L.chunks / f"{name}.errors.jsonl", "".join(dumps_line(e) + "\n" for e in errors))
    write_json_atomic(L.chunks / f"{name}.stats.json", st)
    _finish_gz(out)
    return {"name": name, "sha256": file_sha256(gz), "n": st["papers"], "errors": len(errors)}


def census(stats: list[dict], kept: int) -> dict:
    """Sum the shard statistics into the report numbers."""
    tot = {"papers": 0, "errors": 0, "records": 0, "references": 0, "zero_passage": 0, "empty_title": 0,
           "empty_abstract": 0, "body_bytes": 0, "text_embed_bytes": 0}
    by_kind = {k: 0 for k in chunker.KINDS}
    tok = {k: 0 for k in chunker.KINDS}
    per_paper: list[int] = []
    for s in stats:
        for k in tot:
            tot[k] += s.get(k, 0)
        for k, v in s["records_by_kind"].items():
            by_kind[k] = by_kind.get(k, 0) + v
        for k, v in s["tokens_by_kind"].items():
            tok[k] = tok.get(k, 0) + v
        per_paper += s["records_per_paper"]
    p = tot["papers"]

    def share(x, d):
        return round(x / d, 6) if d else 0.0

    return {
        "kept_rows": kept, "papers": p, "errors": tot["errors"],
        "records_total": tot["records"], "records_by_kind": by_kind,
        "records_per_paper": percentiles(per_paper),
        "tokens_total": sum(tok.values()), "tokens_by_kind": tok,
        "references": tot["references"],
        "zero_passage_papers": tot["zero_passage"], "empty_title": tot["empty_title"],
        "empty_abstract": tot["empty_abstract"],
        "equation_share": share(by_kind.get("equation", 0), tot["records"]),
        "body_bytes": tot["body_bytes"], "text_embed_bytes": tot["text_embed_bytes"],
        "projected": {"vectors_bytes": tot["records"] * VECTOR_BYTES_PER_RECORD,
                      "sqlite_bytes": int(SQLITE_BODY_FACTOR * tot["body_bytes"])},
        "error_share": share(tot["errors"], tot["errors"] + p),
        "zero_passage_share": share(tot["zero_passage"], p),
        "empty_title_share": share(tot["empty_title"], p),
        "empty_abstract_share": share(tot["empty_abstract"], p),
    }


def _shards(rows: list[dict], size: int) -> list[tuple[str, list[tuple[str, str]]]]:
    items = [(r["paper_id"], id_line(r)) for r in rows]
    return [(f"shard-{i // size:04d}", items[i:i + size]) for i in range(0, len(items), size)]


class ChunkStage(Stage):
    name = NAME
    order = ORDER
    needs = NEEDS
    config_keys = ("shard_papers", "seed")

    def code_files(self):
        return super().code_files() + [Path(_stage_inventory.__file__), CHUNKER_PATH]

    def outputs(self, ctx):
        return [ctx.layout.chunks, ctx.layout.reports / "sample-papers.tsv"]

    def shard_sha256(self, ctx, name):
        p = ctx.layout.chunks / f"{name}.jsonl.gz"
        return file_sha256(p) if p.is_file() else None

    def run(self, ctx: Context) -> StageResult:
        L: Layout = ctx.layout
        L.chunks.mkdir(parents=True, exist_ok=True)
        rows = kept_rows(ctx)
        seed = ctx.cfg.get("seed")
        shards = _shards(rows, int(ctx.cfg.get("shard_papers") or 1000))
        ctx.set_shards_total(len(shards))
        todo = [(n, items) for n, items in shards
                if not (ctx.shard(n) and (L.chunks / f"{n}.jsonl.gz").is_file()
                        and (L.chunks / f"{n}.stats.json").is_file())]
        ctx.log(f"{len(rows)} papers in {len(shards)} shards; {len(todo)} to do")
        args = [(n, str(L.root), items, seed) for n, items in todo]
        for _, res in parallel(chunk_shard, args, ctx.workers):
            ctx.record_shard(res["name"], res["sha256"], res["n"])
            ctx.log(f"{res['name']}: {res['n']} papers, {res['errors']} errors")
        stats, errors = [], []
        for n, _ in shards:
            stats.append(json.loads((L.chunks / f"{n}.stats.json").read_text(encoding="utf-8")))
            ep = L.chunks / f"{n}.errors.jsonl"
            if ep.is_file():
                errors += [json.loads(x) for x in ep.read_text(encoding="utf-8").splitlines() if x.strip()]
        write_text_atomic(L.chunks / "errors.jsonl", "".join(dumps_line(e) + "\n" for e in errors))
        nums = census(stats, len(rows))
        sample = sorted((s for st in stats for s in st["sample"]), key=lambda r: r["key"])[:SAMPLE_PAPERS]
        head = ["arxiv_id", "paper_id", "title", "first_passage"] + [f"n_{k}" for k in chunker.KINDS]
        tsv = ["\t".join(head)] + ["\t".join([s["arxiv_id"], s["paper_id"], s["title"], s["first_passage"]]
                                            + [str(s["counts"].get(k, 0)) for k in chunker.KINDS]) for s in sample]
        write_text_atomic(L.reports / "sample-papers.tsv", "\n".join(tsv) + "\n")
        summary = (f"census: papers {nums['papers']}; records total {nums['records_total']}; tokens total "
                   f"{nums['tokens_total']}; equation share {nums['equation_share']}; errors {nums['errors']}")
        return StageResult(numbers=nums, examples=errors, summary=summary, errors_file="chunks/errors.jsonl",
                           params={"shard_papers": ctx.cfg.get("shard_papers"), "seed": seed,
                                   "workers": ctx.workers,
                                   "equation_dense": {"value": ctx.cfg.get("equation_dense"), "status": "unused"},
                                   "chunker_sha256": file_sha256(CHUNKER_PATH)})

    def checks(self, ctx: Context) -> list[Check]:
        n = ctx.result.numbers
        g = ctx.gate
        return [Check("error_share", n["error_share"], g("error_share", MAX_ERROR_SHARE), "<="),
                Check("zero_passage_share", n["zero_passage_share"], g("zero_passage_share", MAX_ZERO_PASSAGE_SHARE),
                      "<="),
                Check("empty_title_share", n["empty_title_share"], g("empty_title_share", MAX_EMPTY_TITLE_SHARE), "<="),
                Check("empty_abstract_share", n["empty_abstract_share"],
                      g("empty_abstract_share", MAX_EMPTY_ABSTRACT_SHARE), "<="),
                # every kept paper is either chunked or listed as an error
                Check("coverage_missing", n["kept_rows"] - n["papers"] - n["errors"], g("coverage_missing", 0), "==")]


STAGE = ChunkStage()
