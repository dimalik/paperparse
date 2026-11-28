"""S11 ``cards``: paper cards and their vectors (design §6, C13; stage row S11; PKG-20261127-178).

``run cards [--model ID] [--endpoint URL]…``

Cards (``corpus/cards.py``): ``card0`` (title + abstract; the arXiv ones from ``meta/arxiv-meta.jsonl``
when the parsed ones are empty) for every paper of ``corpus.sqlite``, and, when the ``enrich`` stage
has finished (any gate) and is current, ``card1`` and ``card1-intext`` (card0 + the grounded lines of
the paper's enrich record of that profile; a paper without a current record keeps its card0 text, so
every profile covers every paper). Each profile is one file ``cards/<profile>/cards.sqlite`` (tables
``card``, ``card_fts``; ``corpus/db.py: write_card_db``): ``corpus.sqlite`` itself belongs to ``lex``
(its manifest records the file's sha256) and is never written here. A file is rewritten only when its
card set (``card_rows_digest``) changed; a profile no longer built is removed (sole writer).

Vectors: for ``--model ID``, else every model of ``index.json: embedders``, the cards of every
profile are embedded through the model's local endpoints (``--endpoint`` URLs, else ``serve-model.sh
<profile> status``) with the embed stage's pool, version lock and reference-vector smoke (exit 5 when
no endpoint answers or the smoke fails; nothing written for that model) into
``cards/<profile>/<vector set>/cards.{f16,ids}.npy`` + ``meta.json`` (``cards_digest`` = the card set
they were made from; search refuses vectors of another set). A vector set whose card set and model
fields (``HASHED_SPEC_FIELDS``) are unchanged is kept: a rerun asks nothing. Empty cards are not
embedded (counted). Hosted models are refused (card vectors are for the local arms).

Input hash: the ``lex`` shard (``corpus.sqlite``), ``meta/arxiv-meta.jsonl`` and, when used, the enrich
profile id and the ``enrich`` manifest's shard digests (records per group). The models embedded are
options, not inputs (each vector set carries its own card digest and model fields). Code hash: this
module + ``CARDS_FORMAT``, ``VECTORS_FORMAT``, ``EMBED_FORMAT``.

Checks (blocking, id sets, fixed thresholds): ``card0_coverage_id_mismatch`` = 0 (card0 ids = paper
ids), with an enrich profile ``card1_coverage_id_mismatch`` = 0 (card1 and card1-intext ids = paper ids)
and ``card1_enriched_id_mismatch`` = 0 (papers whose card1 has model lines = papers with a current
record), ``card_fts_id_mismatch`` = 0 (per file, ``card_fts`` ids = ``card`` ids), for the models of
this run ``card_vectors_id_mismatch`` = 0 (vector ids = non-empty card ids, in order) and
``card_vectors_max_norm_deviation`` ≤ 0.001, with an enrich profile ``facet_rows`` ≥ 1. Advisory:
``enrich_current`` (an enrich manifest exists but is unfinished or stale: card0 only) and
``embedders_without_current_card_vectors`` = 0 (models of ``index.json: embedders``). Numbers: cards per
profile, the share of papers whose card1 has model lines, mean card length, the share of card0 that
used the arXiv abstract (title), empty cards, vectors per model and profile.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from .layout import Layout
from .stages import (EXIT_GATE, EXIT_USAGE, Check, Context, Stage, StageError, StageResult, file_sha256,
                     load_manifest)

__all__ = ["STAGE", "META_FILE", "MAX_NORM_DEVIATION"]

NAME = "cards"
ORDER = 93
NEEDS = ["lex"]

META_FILE = "meta/arxiv-meta.jsonl"
DB_NAME = "corpus.sqlite"
MAX_NORM_DEVIATION = 0.001


def _triple_sha(d: Path) -> str | None:
    """sha256 over the vector files and ``meta.json`` of a card vector set (None when one is missing)."""
    from ..corpus.cards import VECTOR_SHARD
    files = [d / f"{VECTOR_SHARD}.f16.npy", d / f"{VECTOR_SHARD}.ids.npy", d / "meta.json"]
    if not all(f.is_file() for f in files):
        return None
    return hashlib.sha256("".join(f"{f.name}\t{file_sha256(f)}\n" for f in files).encode()).hexdigest()


class CardsStage(Stage):
    name = NAME
    order = ORDER
    needs = NEEDS
    formats = ("CARDS_FORMAT", "VECTORS_FORMAT", "EMBED_FORMAT")
    options = ("model", "endpoint")

    def gate_role(self, cfg: dict) -> str:
        return "ran"  # design §2.4: S10–S14 never stop the pilot; a failed gate warns

    # --- configuration ------------------------------------------------------------------------

    @staticmethod
    def _models(options: dict, cfg: dict) -> list[str]:
        if options.get("model"):
            return [options["model"]]
        return [m for m in cfg.get("embedders") or [] if isinstance(m, str)]

    def validate_options(self, options: dict, cfg: dict) -> None:
        from .stage_embed import EmbedStage
        models = self._models(options, cfg)
        if options.get("endpoint") and len(models) != 1:
            raise StageError("usage", "--endpoint needs exactly one model: give --model ID", EXIT_USAGE)
        for m in models:
            sp = EmbedStage._spec(m)
            if not sp.local:
                raise StageError("usage", f"{m} is hosted: card vectors are made with the local arms only",
                                 EXIT_USAGE)

    def _enrich(self, layout: Layout, cfg: dict) -> dict:
        """``{"used": True, "profile_id", "shards"}`` when the enrich stage finished (any gate) and is
        current; else ``{"used": False, "why"}`` (card0 only)."""
        from .stages import get_stage, stage_hashes
        man = load_manifest(layout, "enrich")
        if man is None:
            return {"used": False, "why": "not run"}
        if man.get("status") != "done":
            return {"used": False, "why": "not finished"}
        try:
            st = get_stage("enrich")
            ins, code = stage_hashes(layout, cfg, st)
            pid = st._profile_id(cfg)
        except StageError:
            return {"used": False, "why": "bad settings"}
        if man.get("inputs_sha256") != ins or man.get("code_sha256") != code:
            return {"used": False, "why": "stale"}
        return {"used": True, "profile_id": pid,
                "shards": {k: v.get("sha256") for k, v in sorted((man.get("shards") or {}).items())}}

    def inputs(self, ctx: Context) -> dict:
        ins = super().inputs(ctx)
        meta = ctx.root / META_FILE
        ins["meta_sha256"] = file_sha256(meta) if meta.is_file() else None
        ins["enrich"] = self._enrich(ctx.layout, ctx.cfg)
        return ins

    def outputs(self, ctx: Context) -> list[Path]:
        """What ``--redo`` deletes: the card files. Vector sets stay: each is kept only while its card
        digest and model fields are current (re-embedding is the costly part)."""
        from ..corpus.cards import PROFILES
        from ..corpus.db import card_db_path
        return [card_db_path(ctx.root, p) for p in PROFILES]

    def shard_sha256(self, ctx: Context, name: str) -> str | None:
        p = ctx.root / name
        if name.endswith(".sqlite"):
            return file_sha256(p) if p.is_file() else None
        return _triple_sha(p) if p.is_dir() else None

    # --- run ----------------------------------------------------------------------------------

    def run(self, ctx: Context) -> StageResult:
        from ..corpus.cards import PROFILES, build_cards, load_arxiv_meta
        from ..corpus.db import SqliteStore, card_db_path, card_rows_digest, read_card_db, write_card_db

        L = ctx.layout
        root = L.root
        store = SqliteStore(root / DB_NAME)
        try:
            papers = store.papers_for_cards()
        finally:
            store.close()
        en = self._enrich(L, ctx.cfg)
        prof_id = en["profile_id"] if en["used"] else ""
        if not en["used"]:
            ctx.log(f"enrich {en['why']}: card0 only")
        info: dict = {}
        rows = list(build_cards(root, prof_id, papers=papers, meta=load_arxiv_meta(root / META_FILE), info=info))
        by: dict = {}
        for r in rows:
            by.setdefault(r["profile"], []).append(r)
        ctx.set_shards_total(len(by))
        shards = ctx.manifest.setdefault("shards", {})
        written = []
        for prof in PROFILES:
            path = card_db_path(root, prof)
            rel = path.relative_to(root).as_posix()
            if prof not in by:  # sole writer: a profile no longer built goes, with its vectors
                if path.parent.exists():
                    import shutil
                    shutil.rmtree(path.parent)
                    ctx.log(f"removed cards/{prof}/ (not built now)")
                for k in [k for k in shards if k.startswith(f"cards/{prof}/")]:
                    del shards[k]
                ctx.save()
                continue
            rs = by[prof]
            digest = card_rows_digest(rs)
            cur = None
            if path.is_file():
                try:
                    cur = read_card_db(path)["meta"].get("digest")
                except Exception:  # noqa: BLE001 - an unreadable file is rewritten
                    cur = None
            if cur != digest:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
                tmp.unlink(missing_ok=True)
                write_card_db(tmp, prof, rs)
                os.replace(tmp, path)
                written.append(prof)
                ctx.log(f"cards/{prof}: {len(rs)} cards written")
            ctx.record_shard(rel, file_sha256(path), len(rs))
        vec_numbers = self._vectors(ctx, by)
        n = len(papers)
        enriched = {r["paper_id"] for r in by.get("card1", []) if r["fidelity"].startswith("enrich:")}
        numbers = {
            "papers": n, "cards": {p: len(v) for p, v in by.items()}, "written_now": written,
            "enrich": {k: v for k, v in en.items() if k != "shards"},
            "card1_enriched": len(enriched) if prof_id else None,
            "card1_enriched_share": round(len(enriched) / n, 4) if (prof_id and n) else None,
            "record_issues": info.get("record_issues"),
            "mean_chars": {p: round(sum(len(r["text"]) for r in v) / len(v), 1) if v else 0.0 for p, v in by.items()},
            "empty_cards": {p: sum(1 for r in v if not r["text"].strip()) for p, v in by.items()},
            "card0_arxiv_abstract_share": round(info["arxiv_abstract"] / n, 4) if n else None,
            "card0_arxiv_title_share": round(info["arxiv_title"] / n, 4) if n else None,
            "vectors": vec_numbers,
        }
        ctx.manifest["card_profiles"] = sorted(by)
        ctx.save()
        self._rows = by
        summary = (f"cards for {n} papers: " + ", ".join(f"{p} {len(v)}" for p, v in sorted(by.items()))
                   + (f"; card1 with model lines {len(enriched)} ({numbers['card1_enriched_share']})" if prof_id
                      else f"; enrich {en['why']}: card0 only")
                   + f"; vectors: {', '.join(sorted(vec_numbers)) or 'none'}")
        return StageResult(numbers=numbers, summary=summary,
                           params={"profiles": sorted(by), "enrich_profile": prof_id or None,
                                   "models": self._models(ctx.options, ctx.cfg)})

    def _vectors(self, ctx: Context, by: dict) -> dict:
        """Embed every profile's cards for the run's models (only the sets that are not current)."""
        import numpy as np

        from ..corpus.cards import card_vector_dir, write_card_vectors
        from ..corpus.db import card_rows_digest
        from ..corpus.vecstore import VecStore
        from . import stage_embed

        out: dict = {}
        self._made: list = []
        for m in self._models(ctx.options, ctx.cfg):
            es = stage_embed.STAGE.instance({"model": m, "endpoint": ctx.options.get("endpoint")}, ctx.cfg)
            sp = es.spec
            fields = {f: getattr(sp, f) for f in stage_embed.HASHED_SPEC_FIELDS}
            todo = []
            for prof, rs in sorted(by.items()):
                vdir = card_vector_dir(ctx.root, prof, sp.model_id)
                vm = VecStore(vdir).meta() if vdir.is_dir() else {}
                digest = card_rows_digest(rs)
                if vm.get("cards_digest") == digest and vm.get("model_spec") == fields and _triple_sha(vdir):
                    out.setdefault(sp.model_id, {})[prof] = {"vectors": int(vm.get("n") or 0), "embedded_now": False}
                    self._made.append((sp.model_id, prof, vdir, False))
                    ctx.record_shard(vdir.relative_to(ctx.root).as_posix(), _triple_sha(vdir), int(vm.get("n") or 0))
                    continue
                todo.append((prof, rs, vdir, digest))
            if not todo:
                ctx.log(f"{sp.model_id}: card vectors current for {', '.join(sorted(by))}; nothing to embed")
                continue
            es._root = ctx.root
            eps = es._make_embedders(None)
            pre = es._preflight_local(ctx, eps)
            threads = max(1, min(ctx.workers, stage_embed.LOCAL_THREADS_MAX))
            from ..corpus.embed import _est_tokens
            for prof, rs, vdir, digest in todo:
                keep = [r for r in sorted(rs, key=lambda r: r["paper_id"]) if r["text"].strip()]
                uniq: dict = {}
                for r in keep:
                    uniq.setdefault(r["text_sha256"], r["text"])  # the model's document template: embed_items
                items = sorted(uniq.items(), key=lambda kv: (len(kv[1]), kv[0]))
                batches = stage_embed.make_batches(items, lambda t: _est_tokens(t[:sp.max_chars]))
                try:
                    vec = stage_embed._run_pool(eps, batches, threads, ctx.log) if batches else {}
                except stage_embed.InputRejected as e:
                    ids = [r["paper_id"] for r in keep if r["text_sha256"] == e.sha]
                    raise StageError("input_rejected", f"cards/{prof}: the endpoint refuses the card of {ids} ({e}); "
                                                       f"a rerun will not help: send this JSON and logs/cards.log",
                                     EXIT_GATE, paper_ids=ids, profile=prof)
                mat = (np.stack([vec[r["text_sha256"]] for r in keep]).astype(np.float16) if keep
                       else np.zeros((0, sp.out_dim or 0), dtype=np.float16))
                write_card_vectors(vdir, [r["paper_id"] for r in keep], mat, model_id=sp.model_id, digest=digest,
                                   model_spec=fields, profile=prof, empty=len(rs) - len(keep), unique=len(uniq),
                                   vllm_version=pre.get("vllm_version"), lock_version=pre.get("lock_version"),
                                   smoke_min_cosine=pre.get("smoke_min_cosine"), backend=pre.get("backend"))
                ctx.record_shard(vdir.relative_to(ctx.root).as_posix(), _triple_sha(vdir), len(keep))
                out.setdefault(sp.model_id, {})[prof] = {"vectors": len(keep), "embedded_now": True,
                                                         "empty": len(rs) - len(keep)}
                self._made.append((sp.model_id, prof, vdir, True))
                ctx.log(f"{sp.model_id} cards/{prof}: {len(keep)} vectors ({len(uniq)} unique texts)")
        return out

    # --- checks -------------------------------------------------------------------------------

    def checks(self, ctx: Context) -> list[Check]:
        import numpy as np

        from ..corpus.cards import VECTOR_SHARD, card_vector_dir, current_records
        from ..corpus.db import SqliteStore, card_db_path, card_rows_digest, read_card_db
        from ..corpus.vecstore import VecStore
        from ..enrich.store import facet_rows

        root = ctx.root
        store = SqliteStore(root / DB_NAME)
        try:
            papers = {p["paper_id"] for p in store.papers_for_cards()}
        finally:
            store.close()
        by = self._rows
        files = {p: read_card_db(card_db_path(root, p)) for p in by}
        ids = {p: {r["paper_id"] for r in f["rows"]} for p, f in files.items()}
        n = ctx.result.numbers
        out = [Check("card0_coverage_id_mismatch", len(ids.get("card0", set()) ^ papers), 0, "==")]
        en = n["enrich"]
        if en.get("used"):
            mis = len(ids.get("card1", set()) ^ papers) + len(ids.get("card1-intext", set()) ^ papers)
            out.append(Check("card1_coverage_id_mismatch", mis, 0, "=="))
            recs, _ = current_records(root, en["profile_id"], sorted(papers))
            lines = {r["paper_id"] for r in files.get("card1", {}).get("rows", []) if r["fidelity"].startswith("enrich:")}
            out.append(Check("card1_enriched_id_mismatch", len(lines ^ set(recs)), 0, "=="))
            fr = facet_rows(root)
            out.append(Check("facet_rows", fr if fr is not None else 0, 1, ">="))
        fts_bad = sum(len(set(f["fts_ids"]) ^ ids[p]) + (f["fts_rows"] - len(set(f["fts_ids"]))) for p, f in files.items())
        out.append(Check("card_fts_id_mismatch", fts_bad, 0, "=="))
        made = getattr(self, "_made", [])
        if made:
            id_bad, dev = 0, 0.0
            for model_id, prof, vdir, _ in made:
                want = [r["paper_id"] for r in sorted(by[prof], key=lambda r: r["paper_id"]) if r["text"].strip()]
                vs = VecStore(vdir)
                if vs.shard(VECTOR_SHARD) is None or vs.meta().get("cards_digest") != card_rows_digest(by[prof]):
                    id_bad += len(want)
                    continue
                vid, vec = vs.open_shard(VECTOR_SHARD)
                got = [i.decode("ascii") for i in vid.tolist()]
                id_bad += len(set(want) ^ set(got)) + (len(got) - len(set(got))) + (want != got)
                if vec.shape[0]:
                    x = np.asarray(vec, dtype=np.float32)
                    if not np.isfinite(x).all():
                        dev = float("inf")
                    else:
                        dev = max(dev, float(np.max(np.abs(np.linalg.norm(x, axis=1) - 1.0))))
            out.append(Check("card_vectors_id_mismatch", id_bad, 0, "=="))
            out.append(Check("card_vectors_max_norm_deviation", round(dev, 6), MAX_NORM_DEVIATION, "<="))
        man = load_manifest(ctx.layout, "enrich")
        out.append(Check("enrich_current", int(en.get("used") or man is None), 1, "==", advisory=True))
        missing = 0
        from ..corpus import models as _models
        for m in ctx.cfg.get("embedders") or []:
            try:
                mid = _models.spec(m).model_id
            except ValueError:
                missing += 1
                continue
            for prof in by:
                vdir = card_vector_dir(root, prof, mid)
                vm = VecStore(vdir).meta() if vdir.is_dir() else {}
                missing += vm.get("cards_digest") != card_rows_digest(by[prof])
        out.append(Check("embedders_without_current_card_vectors", missing, 0, "==", advisory=True))
        return out


STAGE = CardsStage()
