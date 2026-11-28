"""S11 ``cards``: paper cards and their vectors (design §6, C13; stage row S11; PKG-20261127-178).

``run cards [--model ID] [--endpoint URL]…``

Cards (``corpus/cards.py``): ``card0`` (title + abstract; the arXiv ones from ``meta/arxiv-meta.jsonl``
when the parsed ones are empty) for every paper of ``corpus.sqlite`` and, when the ``enrich`` stage has
finished (any gate) and is current, ``card1`` and ``card1-intext`` (card0 + the grounded lines of the
paper's current enrich record — ``enrich.run.current_records``, the one definition; a paper without one
keeps its card0 text, so every profile covers every paper). An enrich manifest that is unfinished or out
of date stops the stage (exit 2: run enrich first); only an index where enrich never ran gets card0
alone, and card1 sets left from an earlier enrich are then refused, never deleted implicitly. Each
profile is one file ``cards/<profile>/cards.sqlite`` (``card``, ``card_fts``) written by
``corpus/db.py: write_card_db``; ``corpus.sqlite`` belongs to ``lex`` (its manifest records the file's
sha256) and is never written here. A card file is kept only when its content (the rows as stored,
their text hashed again, and ``card_fts`` holding exactly those rows) equals what this run builds;
otherwise it is rewritten — with or without ``--redo``, which deletes nothing here.

Refusals (exit 2, "run enrich first") come from ``preflight``, before ``--redo`` deletes the manifest
and before any card file is written: enrich unfinished or out of date, enrich never ran while card1
sets exist, or the records / ``enrich.sqlite`` no longer hash as the enrich manifest recorded (an edit
outside the stage publishes nothing).

Vectors: for ``--model ID``, else every model of ``index.json: embedders``, the cards of every profile
are embedded through the model's local endpoints (``--endpoint`` URLs, else ``serve-model.sh <profile>
status``) with the embed stage's pool, version lock and reference-vector smoke (exit 5 when no endpoint
answers or the smoke fails) into ``cards/<profile>/<vector set>/cards.{f16,ids}.npy`` + ``meta.json``
(``cards_digest`` = the card set they were made from; search refuses vectors of another set). A set is
kept when its card digest and model fields are unchanged, its vector and id files hash as its
``meta.json`` records and the set hashes as the previous manifest recorded; every other directory under ``cards/<profile>/`` that is not a current set is removed (sole
writer), and every kept set is recorded, so ``verify`` hashes every file. Hosted models are refused.

Input hash: the ``lex`` shard (``corpus.sqlite``), ``meta/arxiv-meta.jsonl`` and, when an enrich
manifest exists, its profile id and recorded record-group digests (not ``enrich-sqlite``, never a
reason string; whether enrich is current is decided in ``run``). Code hash: this module + ``CARDS_FORMAT``, ``VECTORS_FORMAT``, ``EMBED_FORMAT``.

Checks (blocking, id sets, fixed thresholds): ``card0_coverage_id_mismatch`` = 0; with enrich
``card1_coverage_id_mismatch`` = 0, ``card1_enriched_id_mismatch`` = 0 (papers whose card1 has model
lines = papers with a current record), ``enrich_records_mismatch`` = 0 (the record-group digests of what
this run read = the enrich manifest's: a record edited outside the stage is caught),
``enrich_table_mismatch`` = 0 (``enrich.run.table_digest`` = the manifest's ``enrich-sqlite``) and
``facet_rows`` ≥ 1; ``card_fts_id_mismatch`` = 0; for the models of this run
``card_vectors_id_mismatch`` = 0 and ``card_vectors_max_norm_deviation`` ≤ 0.001. Advisory:
``embedders_without_current_card_vectors`` = 0 (models of ``index.json: embedders``). Numbers: cards
per profile, the share of papers whose card1 has model lines, mean card length, the share of card0 that
used the arXiv abstract (title), empty cards, vectors per model and profile.
"""

from __future__ import annotations

import hashlib
import os
import shutil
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
        """``{"state": "absent"}`` (never run), ``{"state": "used", "profile_id", "shards"}`` (finished,
        any gate, current) or ``{"state": "refuse", "why"}``."""
        from .stage_enrich import TABLE_SHARD
        from .stages import get_stage, stage_hashes
        man = load_manifest(layout, "enrich")
        if man is None:
            return {"state": "absent"}
        if man.get("status") != "done":
            return {"state": "refuse", "why": f"enrich has not run to the end (status {man.get('status')})"}
        try:
            st = get_stage("enrich")
            ins, code = stage_hashes(layout, cfg, st)
            pid = st._profile_id(cfg)
        except StageError as e:
            return {"state": "refuse", "why": f"enrich settings: {e}"}
        if man.get("inputs_sha256") != ins or man.get("code_sha256") != code:
            return {"state": "refuse", "why": "enrich is out of date"}
        return {"state": "used", "profile_id": pid,
                "shards": {k: v.get("sha256") for k, v in sorted((man.get("shards") or {}).items()) if k != TABLE_SHARD}}

    def inputs(self, ctx: Context) -> dict:
        ins = super().inputs(ctx)
        meta = ctx.root / META_FILE
        ins["meta_sha256"] = file_sha256(meta) if meta.is_file() else None
        ins["enrich"] = self._enrich_input(ctx.layout, ctx.cfg)
        return ins

    @staticmethod
    def _enrich_input(layout: Layout, cfg: dict) -> dict | None:
        """What the enrich manifest records (profile id, record-group digests), whatever its state: a
        stale or unfinished enrich then reaches ``run``, which refuses with "run enrich first"."""
        from .stage_enrich import TABLE_SHARD
        from .stages import get_stage
        man = load_manifest(layout, "enrich")
        if man is None:
            return None
        try:
            pid = get_stage("enrich")._profile_id(cfg)
        except StageError:
            pid = None
        return {"profile_id": pid, "shards": {k: v.get("sha256") for k, v in sorted((man.get("shards") or {}).items())
                                              if k != TABLE_SHARD}}

    def outputs(self, ctx: Context) -> list[Path]:
        """Nothing for ``--redo`` to delete: every card file is rewritten when its digests change and every
        vector set is kept only while current, so a refused run (stale enrich) never loses a card set."""
        return []

    def shard_sha256(self, ctx: Context, name: str) -> str | None:
        p = ctx.root / name
        if name.endswith(".sqlite"):
            return file_sha256(p) if p.is_file() else None
        return _triple_sha(p) if p.is_dir() else None

    # --- run ----------------------------------------------------------------------------------

    def _records(self, ctx: Context, en: dict) -> tuple[dict, dict]:
        """``({paper_id: (record, file sha256)}, {group: digest recomputed})`` over every kept paper."""
        from ..enrich.run import current_records
        from .stages import get_stage
        st = get_stage("enrich")
        groups = st._groups(ctx)
        pids = [r["paper_id"] for _, g in groups for r in g]
        recs = current_records(ctx.root, st._profile(ctx.cfg), pids, st._require(ctx.cfg))
        return recs, {name: st._group_digest(rows, recs)[0] for name, rows in groups}

    def preflight(self, layout: Layout, cfg: dict, options: dict) -> None:
        """Refusals decided before ``--redo`` deletes anything (the previous manifest stays): enrich
        unfinished or out of date; enrich never ran but card1 sets exist; the records or the facet table
        no longer match what the enrich manifest recorded (edited outside the stage). Exit 2."""
        from ..corpus.cards import ENRICHED
        from ..corpus.db import card_db_path
        from ..enrich.run import table_digest
        from .stage_enrich import TABLE_SHARD
        self._pre = None
        en = self._enrich(layout, cfg)
        if en["state"] == "refuse":
            raise StageError("needs", f"{en['why']}: run enrich first (cards would mix records of another "
                                      f"state)", EXIT_USAGE)
        if en["state"] == "absent":
            left = [p for p in ENRICHED if card_db_path(layout.root, p).exists()]
            if left:
                raise StageError("needs", f"enrich has no manifest but cards/{', cards/'.join(left)} exist from an "
                                          f"earlier enrich: run enrich first (they are never removed implicitly)",
                                 EXIT_USAGE, profiles=left)
            self._pre = (str(layout.root), en, {}, {})
            return
        ctx = Context(layout, cfg, self, {})
        recs, groups = self._records(ctx, en)
        shards = (load_manifest(layout, "enrich") or {}).get("shards") or {}
        bad = sorted(g for g, d in groups.items() if (shards.get(g) or {}).get("sha256") != d)
        bad += sorted(g for g in shards if g != TABLE_SHARD and g not in groups)
        if bad:
            raise StageError("needs", f"enrich records differ from what the enrich manifest recorded (groups "
                                      f"{', '.join(bad[:5])}): run enrich first", EXIT_USAGE, groups=bad)
        if table_digest(layout.root)["sha256"] != (shards.get(TABLE_SHARD) or {}).get("sha256"):
            raise StageError("needs", "enrich.sqlite differs from what the enrich manifest recorded: run enrich "
                                      "first", EXIT_USAGE)
        self._pre = (str(layout.root), en, recs, groups)

    def run(self, ctx: Context) -> StageResult:
        from ..corpus.cards import PROFILES, build_cards, load_arxiv_meta
        from ..corpus.db import (CARD_FILE_FORMAT, CARD_SCHEMA, SqliteStore, card_db_content, card_db_path,
                                 card_rows_digest, write_card_db)

        L = ctx.layout
        root = L.root
        pre = getattr(self, "_pre", None)
        if pre is None or pre[0] != str(root):  # run() without run_stage: the same refusals first
            self.preflight(L, ctx.cfg, ctx.options)
            pre = self._pre
        _, en, recs, groups = pre
        self._pre = None
        store = SqliteStore(root / DB_NAME)
        try:
            papers = store.papers_for_cards()
        finally:
            store.close()
        self._recs, self._groups_now = recs, groups
        prof_id = en.get("profile_id") or ""
        if not prof_id:
            ctx.log("enrich never ran: card0 only")
        here = {p["paper_id"] for p in papers}
        info: dict = {}
        rows = list(build_cards(root, prof_id, papers=papers, meta=load_arxiv_meta(root / META_FILE),
                                records={p: r for p, (r, _) in recs.items() if p in here} if prof_id else None,
                                info=info))
        by: dict = {}
        for r in rows:
            by.setdefault(r["profile"], []).append(r)
        ctx.set_shards_total(len(by))
        shards = ctx.manifest.setdefault("shards", {})
        written = []
        for prof in PROFILES:
            if prof not in by:
                continue
            path = card_db_path(root, prof)
            rel = path.relative_to(root).as_posix()
            rs = by[prof]
            want = {"digest": card_rows_digest(rs), "fts_ok": True, "schema": CARD_SCHEMA, "format": CARD_FILE_FORMAT}
            cur = None
            if path.is_file():
                try:
                    cur = card_db_content(path)  # the rows as stored, not card_meta: an edited file is rewritten
                except Exception:  # noqa: BLE001 - an unreadable file is rewritten
                    cur = None
            if cur != want:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
                tmp.unlink(missing_ok=True)
                write_card_db(tmp, prof, rs)
                os.replace(tmp, path)
                written.append(prof)
                ctx.log(f"cards/{prof}: {len(rs)} cards written")
            ctx.record_shard(rel, file_sha256(path), len(rs))
        vec_numbers = self._vectors(ctx, by)
        self._sweep(ctx, by)
        n = len(papers)
        enriched = {r["paper_id"] for r in by.get("card1", []) if r["fidelity"].startswith("enrich:")}
        numbers = {
            "papers": n, "cards": {p: len(v) for p, v in by.items()}, "written_now": written,
            "enrich": {"state": en["state"], "profile_id": en.get("profile_id")},
            "card1_enriched": len(enriched) if prof_id else None,
            "card1_enriched_share": round(len(enriched) / n, 4) if (prof_id and n) else None,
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
                      else "; enrich never ran: card0 only")
                   + f"; vectors: {', '.join(sorted(vec_numbers)) or 'none'}")
        return StageResult(numbers=numbers, summary=summary,
                           params={"profiles": sorted(by), "enrich_profile": prof_id or None,
                                   "models": self._models(ctx.options, ctx.cfg)})

    def _current_set(self, ctx: Context, vdir: Path, digest: str, fields: dict | None) -> bool:
        """A vector set is kept when it was made from this card set (and these model fields, when known),
        its vector and id files hash as its ``meta.json`` records, and the set hashes as the previous
        manifest recorded (no record, e.g. after ``--redo``: the content checks alone)."""
        from ..corpus.vecstore import VecStore
        if not vdir.is_dir():
            return False
        from ..corpus.cards import VECTOR_SHARD
        vs = VecStore(vdir)
        vm = vs.meta()
        sha = _triple_sha(vdir)
        if sha is None or vm.get("cards_digest") != digest or (fields is not None and vm.get("model_spec") != fields):
            return False
        entry = vs.shard(VECTOR_SHARD)  # content: the files hash as their meta.json says (with or without --redo)
        if entry is None or file_sha256(vs.vec_path(VECTOR_SHARD)) != entry.get("sha256") \
                or file_sha256(vs.ids_path(VECTOR_SHARD)) != entry.get("ids_sha256"):
            return False
        prev = ((ctx.previous or {}).get("shards") or {}).get(vdir.relative_to(ctx.root).as_posix())
        return prev is None or prev.get("sha256") == sha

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
                digest = card_rows_digest(rs)
                if self._current_set(ctx, vdir, digest, fields):
                    n = int(VecStore(vdir).meta().get("n") or 0)
                    out.setdefault(sp.model_id, {})[prof] = {"vectors": n, "embedded_now": False}
                    self._made.append((sp.model_id, prof, vdir, False))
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
                if vdir.exists():
                    shutil.rmtree(vdir)  # a fresh set: no field of an older one survives in meta.json
                write_card_vectors(vdir, [r["paper_id"] for r in keep], mat, model_id=sp.model_id, digest=digest,
                                   model_spec=fields, profile=prof, empty=len(rs) - len(keep), unique=len(uniq),
                                   vllm_version=pre.get("vllm_version"), lock_version=pre.get("lock_version"),
                                   smoke_min_cosine=pre.get("smoke_min_cosine"), backend=pre.get("backend"))
                out.setdefault(sp.model_id, {})[prof] = {"vectors": len(keep), "embedded_now": True,
                                                         "empty": len(rs) - len(keep)}
                self._made.append((sp.model_id, prof, vdir, True))
                ctx.log(f"{sp.model_id} cards/{prof}: {len(keep)} vectors ({len(uniq)} unique texts)")
        return out

    def _sweep(self, ctx: Context, by: dict) -> None:
        """Sole writer of ``cards/<profile>/``: record every current vector set, remove every other
        directory, and drop manifest entries whose files are gone."""
        from ..corpus import models as _models
        from ..corpus.cards import PROFILES
        from ..corpus.db import CARD_DB, CARDS_DIR, card_rows_digest
        from ..corpus.vecstore import VecStore
        root = ctx.root
        shards = ctx.manifest.setdefault("shards", {})
        made = {vdir for _, _, vdir, _ in getattr(self, "_made", [])}
        keep: set = set()
        for prof in PROFILES:
            d = root / CARDS_DIR / prof
            if prof in by:
                keep.add(f"{CARDS_DIR}/{prof}/{CARD_DB}")
            if prof not in by or not d.is_dir():
                continue
            digest = card_rows_digest(by[prof])
            for vdir in sorted(x for x in d.iterdir() if x.is_dir()):
                fields = None
                try:
                    from .stage_embed import HASHED_SPEC_FIELDS
                    sp = _models.spec(VecStore(vdir).meta().get("model_id") or "")
                    fields = {f: getattr(sp, f) for f in HASHED_SPEC_FIELDS} if sp.known else None
                except ValueError:
                    fields = None
                rel = vdir.relative_to(root).as_posix()
                if vdir in made or self._current_set(ctx, vdir, digest, fields):
                    ctx.record_shard(rel, _triple_sha(vdir), int(VecStore(vdir).meta().get("n") or 0))
                    keep.add(rel)
                else:
                    shutil.rmtree(vdir)
                    ctx.log(f"removed {rel} (not a current card vector set)")
        for name in [x for x in shards if x not in keep]:
            del shards[name]
        ctx.save()

    # --- checks -------------------------------------------------------------------------------

    def checks(self, ctx: Context) -> list[Check]:
        import numpy as np

        from ..corpus.cards import VECTOR_SHARD, card_vector_dir
        from ..corpus.db import SqliteStore, card_db_path, card_rows_digest, read_card_db
        from ..corpus.vecstore import VecStore
        from ..enrich.run import table_digest
        from ..enrich.store import facet_rows
        from .stage_enrich import TABLE_SHARD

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
        if n["enrich"]["state"] == "used":
            mis = len(ids.get("card1", set()) ^ papers) + len(ids.get("card1-intext", set()) ^ papers)
            out.append(Check("card1_coverage_id_mismatch", mis, 0, "=="))
            lines = {r["paper_id"] for r in files.get("card1", {}).get("rows", []) if r["fidelity"].startswith("enrich:")}
            out.append(Check("card1_enriched_id_mismatch", len(lines ^ (set(self._recs) & papers)), 0, "=="))
            man = load_manifest(ctx.layout, "enrich") or {}
            shards = man.get("shards") or {}
            bad = sum(1 for g, d in self._groups_now.items() if (shards.get(g) or {}).get("sha256") != d)
            bad += sum(1 for g in shards if g != TABLE_SHARD and g not in self._groups_now)
            out.append(Check("enrich_records_mismatch", bad, 0, "=="))
            td = table_digest(root)["sha256"]
            out.append(Check("enrich_table_mismatch", int(td != (shards.get(TABLE_SHARD) or {}).get("sha256")), 0, "=="))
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
