"""S4 ``identity``: one catalog work and one ``local`` version per kept paper; the parse-quality proxy.

Per kept inventory row (inventory order), with its ``meta/arxiv-meta.jsonl`` record:

- found: ``lit.resolve.upsert`` of ``{source: "arxiv", ids: {arxiv, sha256, doi?}, title, authors,
  year, venue: journal_ref, abstract}``; not found: ``{source: "local", ids: {arxiv, sha256},
  title: <parsed title>}``;
- ``add_version(kind="local", label=<parsed version>, pdf_sha256, paper_id, fidelity="chandra",
  n_pages, fetched_at=None)`` unless a version with this ``paper_id`` exists. A second run adds no
  work and no version. ``catalog.sqlite`` is never deleted (``--redo`` re-upserts; later stages add
  their own rows to it).

The proxy reads the parsed title and abstract from ``papers/<paper_id>/paper.json`` by the rule of
``corpus.chunker`` (``textmatch.parsed_title_abstract``) — this stage runs before ``chunk`` — and
writes ``meta/quality.jsonl``: ``{paper_id, arxiv_id, title_sim, abstract_f1, parsed_title,
n_abstract_tokens}`` (scores ``null`` for papers arXiv did not return). Checks over found records
(thresholds in ``index.json: gates``): share with ``title_sim ≥ title_sim_min`` (0.9) ≥ 0.97; share
with ``abstract_f1 ≥ abstract_f1_min`` (0.8) ≥ 0.90; ``coverage_missing`` = 0 (every kept row has a
quality line and a version row).

Shards: ``meta/quality.jsonl`` (file sha256) and ``catalog.sqlite`` (sha256 over the lines
``paper_id → work_id, label, pdf_sha256`` of the kept rows, so ``verify`` re-reads the catalog).
"""

from __future__ import annotations

import hashlib
import json
import shlex

from . import textmatch as tm
from .arxivmeta import read_records
from .layout import Layout, dumps_line, write_text_atomic
from .stage_inventory import kept_rows
from .stage_meta import META_FILE
from .stages import Check, Context, Stage, StageResult, ancestors, file_sha256, parallel, registry

__all__ = ["STAGE", "QUALITY_FILE", "CATALOG_SHARD", "quality_rows", "histogram", "catalog_digest"]

NAME = "identity"
ORDER = 40
NEEDS = ["meta", "bundle"]

QUALITY_FILE = "meta/quality.jsonl"
CATALOG_SHARD = "catalog.sqlite"
TITLE_SIM_MIN = 0.9
TITLE_SIM_SHARE_MIN = 0.97
ABSTRACT_F1_MIN = 0.8
ABSTRACT_F1_SHARE_MIN = 0.90
LOW_TITLE_SIM = 0.5  # with stamp_mismatch: probably a wrong file name
WORST = 50
BINS = 10
TXN_ROWS = 1000  # catalog rows per transaction


def quality_rows(args) -> list[dict]:
    """``args = (index_root, [(paper_id, arxiv_id, meta_title, meta_abstract, found), …])``. Runs in a
    worker process; an unreadable ``paper.json`` gives an empty parsed title and abstract."""
    root, items = args
    L = Layout(root)
    out = []
    for pid, aid, title, abstract, found in items:
        err = None
        try:
            with open(L.papers / pid / "paper.json", encoding="utf-8") as f:
                doc = json.load(f)
            p_title, p_abs = tm.parsed_title_abstract(doc if isinstance(doc, dict) else {})
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError) as e:
            p_title, p_abs, err = "", "", f"{type(e).__name__}: {e}"[:300]
        out.append({"paper_id": pid, "arxiv_id": aid,
                    "title_sim": tm.title_sim(p_title, title) if found else None,
                    "abstract_f1": tm.abstract_f1(p_abs, abstract) if found else None,
                    "parsed_title": " ".join(p_title.split()), "n_abstract_tokens": len(tm.tokens(p_abs)),
                    "_error": err})
    return out


def histogram(values: list[float], bins: int = BINS) -> dict:
    """``{"0.0-0.1": n, …, "0.9-1.0": n}``; 1.0 falls in the last bin."""
    h = [0] * bins
    for v in values:
        h[min(bins - 1, max(0, int(v * bins)))] += 1
    return {f"{i / bins:.1f}-{(i + 1) / bins:.1f}": h[i] for i in range(bins)}


def paper_works(cat) -> dict[str, set[str]]:
    """``{paper_id: {work_id}}`` over every version row with a ``paper_id`` (one scan)."""
    out: dict[str, set[str]] = {}
    for v in cat.versions_by_paper_prefix(""):
        out.setdefault(v["paper_id"], set()).add(v["work_id"])
    return out


def catalog_digest(cat, rows: list[dict]) -> str:
    """sha256 over ``paper_id, work_id (merges followed), label, pdf_sha256`` of the kept rows' local versions."""
    by_pid = paper_works(cat)
    h = hashlib.sha256()
    for r in rows:
        pid = r["paper_id"]
        lines = set()
        for wid in by_pid.get(pid, ()):
            w = cat.get_work(wid) or {"work_id": wid}
            for v in cat.versions(wid):
                if v["paper_id"] == pid and v["kind"] == "local":
                    lines.add(f"{pid}\t{w['work_id']}\t{v['label'] or ''}\t{v['pdf_sha256'] or ''}\n")
        for x in sorted(lines):
            h.update(x.encode("utf-8"))
    return h.hexdigest()


def _open_catalog(root):
    from ..lit.catalog import open_catalog  # lazy: status / gate / verify of other stages never need it
    from ..lit.config import catalog_path

    return open_catalog(catalog_path(root))


class IdentityStage(Stage):
    name = NAME
    order = ORDER
    needs = NEEDS
    formats = ("SHARD_FORMAT", "INVENTORY_FORMAT", "QUALITY_FORMAT", "CATALOG_FORMAT")

    def outputs(self, ctx):
        return [ctx.root / QUALITY_FILE]

    def shard_sha256(self, ctx, name):
        if name == CATALOG_SHARD:
            p = ctx.root / CATALOG_SHARD
            if not p.is_file():
                return None
            cat = _open_catalog(ctx.root)
            try:
                return catalog_digest(cat, kept_rows(ctx))
            finally:
                cat.close()
        return super().shard_sha256(ctx, name)

    def run(self, ctx: Context) -> StageResult:
        from ..lit.resolve import upsert

        rows = kept_rows(ctx)
        recs = {r["paper_id"]: r for r in read_records(ctx.root / META_FILE)}
        ctx.set_shards_total(2)
        size = int(ctx.cfg.get("shard_papers") or 1000)
        items = [(r["paper_id"], r["arxiv_id"], (recs.get(r["paper_id"]) or {}).get("title"),
                  (recs.get(r["paper_id"]) or {}).get("abstract"), bool((recs.get(r["paper_id"]) or {}).get("found")))
                 for r in rows]
        groups = [(str(ctx.root), items[i:i + size]) for i in range(0, len(items), size)]
        qual: dict[str, dict] = {}
        for _, res in parallel(quality_rows, groups, ctx.workers):
            for q in res:
                qual[q["paper_id"]] = q
        ctx.log(f"quality: {len(qual)} papers")
        cat = _open_catalog(ctx.root)
        n_new = n_matched = n_versions = 0
        try:
            have = paper_works(cat)
            for i in range(0, len(rows), TXN_ROWS):
                with cat.transaction():
                    for r in rows[i:i + TXN_ROWS]:
                        m = recs.get(r["paper_id"]) or {}
                        ids = {"arxiv": r["arxiv_id"], "sha256": r["source_sha256"]}
                        if m.get("found"):
                            if m.get("doi"):
                                ids["doi"] = m["doi"]
                            rec = {"source": "arxiv", "ids": ids, "title": m.get("title"),
                                   "authors": m.get("authors") or [], "year": m.get("year"),
                                   "venue": m.get("journal_ref"), "abstract": m.get("abstract")}
                        else:
                            rec = {"source": "local", "ids": ids, "title": qual[r["paper_id"]]["parsed_title"] or None}
                        res = upsert(cat, rec)
                        n_new += res.status == "new"
                        n_matched += res.status != "new"
                        if r["paper_id"] not in have:
                            have[r["paper_id"]] = {res.work_id}
                            cat.add_version(res.work_id, kind="local", label=r.get("version"),
                                            pdf_sha256=r["source_sha256"], paper_id=r["paper_id"],
                                            fidelity="chandra", n_pages=r.get("n_pages"), fetched_at=None)
                            n_versions += 1
                ctx.log(f"catalog: {min(i + TXN_ROWS, len(rows))} / {len(rows)}")
            have = paper_works(cat)
            no_version = sum(1 for r in rows if r["paper_id"] not in have)
            digest = catalog_digest(cat, rows)
            works_total = cat.counts()["work"]
        finally:
            cat.close()
        lines = [{k: v for k, v in qual[r["paper_id"]].items() if k != "_error"} for r in rows if r["paper_id"] in qual]
        write_text_atomic(ctx.root / QUALITY_FILE, "".join(dumps_line(q) + "\n" for q in lines))
        ctx.record_shard(QUALITY_FILE, file_sha256(ctx.root / QUALITY_FILE), len(lines))
        ctx.record_shard(CATALOG_SHARD, digest, len(rows))

        g = ctx.gate
        t_min, a_min = g("title_sim_min", TITLE_SIM_MIN), g("abstract_f1_min", ABSTRACT_F1_MIN)
        found = [q for q in lines if q["title_sim"] is not None]
        ts = [q["title_sim"] for q in found]
        af = [q["abstract_f1"] for q in found]
        status = {r["paper_id"]: r["status"] for r in rows}
        nf = len(found)
        nums = {
            "kept_rows": len(rows), "found": nf, "quality_lines": len(lines),
            "title_sim_share": round(sum(v >= t_min for v in ts) / nf, 6) if nf else None,
            "abstract_f1_share": round(sum(v >= a_min for v in af) / nf, 6) if nf else None,
            "title_sim_hist": histogram(ts), "abstract_f1_hist": histogram(af),
            "stamp_mismatch_low_title": sum(1 for q in found if status.get(q["paper_id"]) == "stamp_mismatch"
                                            and q["title_sim"] < LOW_TITLE_SIM),
            "empty_parsed_abstract": sum(1 for q in found if q["n_abstract_tokens"] == 0),
            "unreadable_paper_json": sum(1 for q in qual.values() if q["_error"]),
            "works_new": n_new, "works_matched": n_matched, "versions_added": n_versions,
            "works_total": works_total,
            "coverage_missing": (len(rows) - len(lines)) + no_version,
        }
        worst = sorted(found, key=lambda q: (q["title_sim"], q["paper_id"]))[:WORST]
        examples = [{"arxiv_id": q["arxiv_id"], "paper_id": q["paper_id"], "title_sim": q["title_sim"],
                     "abstract_f1": q["abstract_f1"], "parsed_title": q["parsed_title"],
                     "arxiv_title": recs[q["paper_id"]]["title"], "status": status.get(q["paper_id"])}
                    for q in worst]

        def phrase(what, v_min, share, share_min):
            ok = share is not None and share >= share_min
            return f"{what} ≥ {v_min:g} share ≥ {share_min:g}: {'ok' if ok else 'FAIL'} (value {share})"

        summary = "; ".join([
            f"identity: {len(rows)} papers; works new {n_new}, matched {n_matched}; versions added {n_versions}",
            phrase("title_sim", t_min, nums["title_sim_share"], g("title_sim_share", TITLE_SIM_SHARE_MIN)),
            phrase("abstract_f1", a_min, nums["abstract_f1_share"], g("abstract_f1_share", ABSTRACT_F1_SHARE_MIN)),
            f"stamp_mismatch with title_sim < {LOW_TITLE_SIM}: {nums['stamp_mismatch_low_title']}",
            f"examples: the {WORST} worst by title_sim"])
        return StageResult(numbers=nums, examples=examples, summary=summary,
                           params={"title_sim_min": t_min, "abstract_f1_min": a_min, "shard_papers": size,
                                   "workers": ctx.workers})

    def checks(self, ctx: Context) -> list[Check]:
        n = ctx.result.numbers
        g = ctx.gate
        return [Check("title_sim_share", n["title_sim_share"], g("title_sim_share", TITLE_SIM_SHARE_MIN), ">="),
                Check("abstract_f1_share", n["abstract_f1_share"], g("abstract_f1_share", ABSTRACT_F1_SHARE_MIN), ">="),
                Check("coverage_missing", n["coverage_missing"], g("coverage_missing", 0), "==")]

    def next_text(self, ctx: Context, gate: str) -> str:
        if gate == "pass":
            return super().next_text(ctx, gate)
        idx = shlex.quote(str(ctx.root))
        if (ctx.result.numbers if ctx.result else {}).get("coverage_missing"):
            return f"stop and send the report: scripts/paperparse-index report --tar --index {idx}"
        later = [s.name for s in registry() if s.order > self.order]
        cont = ""
        if later:  # a stage that needs identity runs past this gate only with --force
            force = " --force" if self.name in ancestors(later[0]) else ""
            cont = f"; continue with scripts/paperparse-index run {later[0]} --index {idx}{force}"
        return (f"send the report (scripts/paperparse-index report --tar --index {idx}); the quality gate "
                f"measures parse quality and does not stop the build{cont}")


STAGE = IdentityStage()
