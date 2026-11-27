"""S9 ``ann``: first-stage indexes over a vector set, the recall check against exact search, the
default first stage (design §4.4, gate G-ANN; PKG-174).

``run ann --model ID [--types hnsw,binary,ivfpq] [--text-form FORM] [--variant NAME] [--redo]``

One run per vector set (``INSTANCES``, like ``embed``): the instance ``ann.<dir>`` reads
``vectors/<dir>/`` (the ``embed.<dir>`` instance must have passed) and writes ``ann/<dir>/``. Without
``--model`` the model is ``index.json: ann.model`` or the only entry of ``embedders``.

- **Row map:** ``vectors/<dir>/rowmap.npz`` from the chunk shards (chunk id → kind, paper, text hash).
- **Types:** ``--types``, else ``index.json: ann.types`` when the set has more than 2 000 000 rows
  (default all three), else none: a set of ≤ 2 000 000 rows needs no first stage and the default is
  ``flat`` (exact shards). With ``--types`` on such a set (the pilot) the types are built and
  measured; the default stays ``flat`` and the measured winner is recorded as ``best_first_stage``.
- **Grid:** ``index.json: ann_grid = {hnsw: {M, efConstruction, efSearch}, ivfpq: {nlist, m, nprobe},
  binary: {rescore}, rescore: […]}`` (lists; defaults ``GRID_DEFAULTS``). Every build-time
  combination is built under ``ann/<dir>/<type>/<key>/`` (``key`` from the effective build
  parameters, e.g. ``M32-efc200``, ``nlist2048-m32``, ``sign``); the recall check measures every
  (build, search-time) combination. ``nlist: null`` = 16 384 at ≥ 2 M rows, else max(256, 4·√n)
  rounded to a power of two; ``m: null`` = 128 when the width allows (else the largest divisor ≤ width/2).
- **Recall check:** ``annrecall``; the sweep table (one row per type and parameter) is the report's
  examples and ``numbers.sweep``; ``ann/<dir>/meta.json`` records the default, the tuned search
  parameters per build and the gate; ``ann/<dir>/recall.json`` keeps the table (a rerun with the
  same builds and grid reuses it instead of measuring again).
- A rerun builds nothing that exists and covers the vectors; ``--redo`` removes ``ann/<dir>/`` and
  the row map first. Build seconds go to ``build-info.json`` (not hashed); the binary codes are a
  pure function of the vectors (byte-identical across runs).

Checks — blocking (correctness): the row map lists exactly the set's chunk ids in row order and
knows every record; every requested build exists, covers a prefix of the vector set and holds as
many rows as it says. Advisory (measurements, G-ANN): recall@100 ≥ 0.95, recall@10 ≥ 0.97 and p95
≤ 120 ms for the chosen type; at least 1 000 queries. A failed G-ANN warns (exit 0): search still
works with the best-recall type and the report says so.

``paperparse-index compact --model ID``: folds the delta (``delta-*`` parts written by
``paperparse-corpus embed``) into an ``extra-NNNN`` part (tombstoned delta rows dropped), adds the
new rows to every build (rebuilt when the set has doubled since it was built), rewrites the row
map, re-runs the recall check on record queries (a build whose chosen parameters now fail recall
is rebuilt once) and refreshes the instance manifest.

Input hash: the ``embed.<dir>`` shards, ``ann_grid``, ``ann`` and the instance options (model, form,
variant, types). Code hash: this module plus ``VECTORS_FORMAT`` and ``ANN_FORMAT`` (``corpus/vindex.py``,
``index/annrecall.py``). FAISS and NumPy are imported inside functions.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

from .layout import DEFAULT_SEED, Layout
from .stages import (EXIT_USAGE, Check, Context, Lock, Stage, StageError, StageResult, load_config, load_manifest,
                     manifest_passes)

__all__ = ["STAGE", "GRID_DEFAULTS", "resolve_grid", "compact", "iter_chunk_info_from_shards", "TYPES"]

NAME = "ann"
ORDER = 90
NEEDS = ["embed"]
INSTANCES = True

TYPES = ("hnsw", "binary", "ivfpq")
GRID_DEFAULTS = {"hnsw": {"M": [32], "efConstruction": [200], "efSearch": [64, 128, 256, 512]},
                 "ivfpq": {"nlist": [None], "m": [None], "nprobe": [16, 32, 64, 128, 256]},
                 "binary": {"rescore": [1000]}, "rescore": [None]}
_BUILD_KEYS = {"hnsw": ("M", "efConstruction"), "ivfpq": ("nlist", "m"), "binary": ()}
_SEARCH_KEY = {"hnsw": ("efSearch", "ef_search"), "ivfpq": ("nprobe", "nprobe")}
MAX_GRID = 64  # combinations per type (bounded)
MIN_QUERIES = 1000


def _ints(v, name, lo, hi, allow_none=False):
    if not isinstance(v, list) or not v:
        raise StageError("usage", f"index.json ann_grid {name} must be a non-empty list", EXIT_USAGE)
    out = []
    for x in v:
        if x is None and allow_none:
            out.append(None)
            continue
        if isinstance(x, bool) or not isinstance(x, int) or not (lo <= x <= hi):
            raise StageError("usage", f"index.json ann_grid {name}: {x!r} is not an integer in [{lo}, {hi}]"
                                      + (" or null" if allow_none else ""), EXIT_USAGE)
        out.append(x)
    return list(dict.fromkeys(out))


def resolve_grid(cfg: dict) -> dict:
    """``index.json: ann_grid`` over the defaults; bad values raise StageError (exit 2)."""
    g = cfg.get("ann_grid") or {}
    if not isinstance(g, dict) or set(g) - set(GRID_DEFAULTS):
        raise StageError("usage", f"index.json ann_grid must be an object with keys from {list(GRID_DEFAULTS)}",
                         EXIT_USAGE)
    out = json.loads(json.dumps(GRID_DEFAULTS))
    for t in TYPES:
        sub = g.get(t) or {}
        if not isinstance(sub, dict) or set(sub) - set(GRID_DEFAULTS[t]):
            raise StageError("usage", f"index.json ann_grid.{t} keys: {list(GRID_DEFAULTS[t])}", EXIT_USAGE)
        for k, v in sub.items():
            if t == "ivfpq" and k in ("nlist", "m"):
                out[t][k] = _ints(v, f"{t}.{k}", 1, 1 << 20, allow_none=True)
            elif k == "rescore":
                out[t][k] = _ints(v, f"{t}.{k}", 1, 32_000)
            else:
                out[t][k] = _ints(v, f"{t}.{k}", 1, 65_536)
    if "rescore" in g:
        out["rescore"] = _ints(g["rescore"], "rescore", 1, 32_000, allow_none=True)
    for t in TYPES:
        n = 1
        for v in out[t].values():
            n *= len(v)
        n *= len(out["rescore"]) if t != "binary" else 1
        if n > MAX_GRID:
            raise StageError("usage", f"index.json ann_grid.{t} has {n} combinations (at most {MAX_GRID})", EXIT_USAGE)
    return out


def _types_option(v) -> list[str]:
    if v is None:
        return []
    items = v if isinstance(v, list) else [x for part in str(v).split(",") for x in [part.strip()] if x]
    bad = sorted(set(items) - set(TYPES))
    if bad or not items:
        raise StageError("usage", f"--types takes a comma-separated list of {list(TYPES)}; got {v!r}", EXIT_USAGE)
    return [t for t in TYPES if t in items]


def _vdir_name(model_id: str, text_form: str, variant: str | None) -> str:
    from .stage_embed import vector_dir_name
    return vector_dir_name(model_id, text_form or "hdr", variant)


def iter_chunk_info_from_shards(paths):
    from ..corpus.vindex import iter_chunk_info_from_shards as it
    return it(paths)


class AnnStage(Stage):
    name = NAME
    order = ORDER
    needs = NEEDS
    config_keys = ("ann_grid", "ann")
    formats = ("VECTORS_FORMAT", "ANN_FORMAT")
    options = ("model", "types", "text_form", "variant")

    model_id: str | None = None
    text_form = "hdr"
    variant: str | None = None
    types: list = []
    vecdir = ""

    def _model(self, options: dict, cfg: dict) -> str:
        from .stage_embed import EmbedStage
        model = options.get("model") or (cfg.get("ann") or {}).get("model")
        if not model:
            emb = cfg.get("embedders") or []
            if len(emb) == 1:
                model = emb[0]
        if not model:
            raise StageError("usage", "ann needs --model ID (or index.json ann.model, or exactly one embedders entry)",
                             EXIT_USAGE)
        return EmbedStage._spec(model).model_id

    def validate_options(self, options: dict, cfg: dict) -> None:
        self._model(options, cfg)
        _types_option(options.get("types"))
        resolve_grid(cfg)
        a = cfg.get("ann")
        if a is not None:
            if not isinstance(a, dict) or set(a) - {"model", "types"}:
                raise StageError("usage", "index.json ann must be an object with keys model, types", EXIT_USAGE)
            if a.get("types") is not None:
                _types_option(a["types"])

    def instance(self, options: dict, cfg: dict) -> "AnnStage":
        st = copy.copy(self)
        st.model_id = self._model(options, cfg)
        st.text_form = options.get("text_form") or "hdr"
        st.variant = options.get("variant") or None
        st.types = _types_option(options.get("types"))
        st.vecdir = _vdir_name(st.model_id, st.text_form, st.variant)
        st.name = f"{NAME}.{st.vecdir}"
        st.variant_of = NAME
        st.instance_options = {"model": st.model_id, "text_form": st.text_form, "variant": st.variant,
                               "types": ",".join(st.types) or None}
        return st

    @property
    def embed_instance(self) -> str:
        return f"embed.{self.vecdir}"

    def inputs(self, ctx: Context) -> dict:
        ins = {"config": {k: ctx.cfg.get(k) for k in self.config_keys}, "needs": {}}
        man = load_manifest(ctx.layout, self.embed_instance) or {}
        ins["needs"][self.embed_instance] = {k: {"sha256": v.get("sha256"), "n": v.get("n")}
                                             for k, v in sorted((man.get("shards") or {}).items())}
        if self.model_id:
            ins["instance"] = {"model": self.model_id, "text_form": self.text_form, "variant": self.variant,
                               "types": list(self.types)}
        return ins

    def outputs(self, ctx):
        if not self.model_id:
            return []
        return [ctx.layout.root / "ann" / self.vecdir, ctx.layout.vectors / self.vecdir / "rowmap.npz"]

    def shard_sha256(self, ctx, name):
        """A build ``<type>/<key>``: the sha256 of its ``meta.json`` (which holds the index file's)."""
        from .stages import file_sha256
        p = ctx.layout.root / "ann" / self.vecdir / name / "meta.json"
        return file_sha256(p) if p.is_file() else None

    # --- helpers ------------------------------------------------------------------------------

    def _chunk_paths(self, L: Layout) -> list[Path]:
        stage = "chunk" if not self.variant else f"chunk.{self.variant}"
        cdir = L.chunks if not self.variant else L.root / f"chunks.{self.variant}"
        man = load_manifest(L, stage) or {}
        return [cdir / f"{n}.jsonl.gz" for n in sorted(k for k, v in (man.get("shards") or {}).items()
                                                        if v.get("status") == "done")]

    def _types_for(self, cfg: dict, rows: int) -> list[str]:
        from ..corpus.vindex import EXACT_MAX_ROWS
        if self.types:
            return list(self.types)
        if rows > EXACT_MAX_ROWS:
            return _types_option((cfg.get("ann") or {}).get("types")) or list(TYPES)
        return []

    # --- run ----------------------------------------------------------------------------------

    def run(self, ctx: Context) -> StageResult:
        from ..corpus import vindex
        from ..corpus.vecstore import VecStore

        L = ctx.layout
        emb = load_manifest(L, self.embed_instance)
        if not manifest_passes(emb):
            raise StageError("needs", f"{self.embed_instance} has not passed; run embed --model {self.model_id} first",
                             EXIT_USAGE, missing=[self.embed_instance])
        vdir = L.vectors / self.vecdir
        vs = VecStore(vdir)
        if not vs.meta().get("shards"):
            raise StageError("needs", f"no vector shards in {vdir}", EXIT_USAGE)
        grid = resolve_grid(ctx.cfg)
        seed = int(ctx.cfg.get("seed") or DEFAULT_SEED)
        paths = self._chunk_paths(L)
        store = None
        if (L.root / "corpus.sqlite").is_file():  # records of delta parts (written by paperparse-corpus embed)
            from ..corpus.db import open_db
            store = open_db(L.root / "corpus.sqlite")
        try:
            src = vindex.record_sources(L.root, vs, store)
            src["base_source"] = lambda: iter_chunk_info_from_shards(paths)
            rm = vindex.load_rowmap(vs, **src)
        finally:
            if store is not None:
                store.close()
        shards = vindex.ShardSet(vs)
        rows = shards.n
        types = self._types_for(ctx.cfg, rows)
        adir = vindex.ann_dir(L.root, self.vecdir)
        ctx.log(f"{self.vecdir}: {rows} rows, dim {shards.dim}; types {types or 'none (exact shards)'}")
        if types:
            try:
                import faiss
            except ImportError:
                raise StageError("no_faiss", "faiss is not importable: install the index extra "
                                             "(pip install 'faiss-cpu>=1.9') or run without --types", EXIT_USAGE)
            faiss.omp_set_num_threads(ctx.workers)
        builds: list[dict] = []
        numbers: dict = {"model_id": self.model_id, "vector_set": self.vecdir, "rows": rows, "dim": shards.dim,
                         "types": types, "built_now": [], "reused": []}
        fp = vindex.fingerprint(shards.parts)
        for t in types:
            for bp in _build_combos(t, grid):
                eff = vindex._check_build(t, bp, rows, shards.dim)
                key = vindex.build_key(t, eff)
                d = adir / t / key
                meta = vindex._read_json(d / "meta.json")
                if meta and meta.get("coverage") == fp and (d / vindex.INDEX_FILE[t]).is_file():
                    numbers["reused"].append(f"{t}/{key}")
                    secs = vindex._read_json(d / "build-info.json").get("seconds")
                else:
                    t0 = time.monotonic()
                    meta = vindex.build_first_stage(t, shards, d, eff, seed=seed, log=ctx.log)
                    secs = round(time.monotonic() - t0, 3)
                    vindex.write_json(d / "build-info.json", {"seconds": secs, "workers": ctx.workers})
                    numbers["built_now"].append(f"{t}/{key}")
                    ctx.log(f"built {t}/{key} in {secs} s")
                ctx.record_shard(f"{t}/{key}", self.shard_sha256(ctx, f"{t}/{key}"), int(meta["n"]))
                builds.append({"type": t, "key": key, "dir": d, "meta": meta, "build_seconds": secs})
        thr = {k: ctx.gate(k, v) for k, v in _thresholds().items()}
        sweep, qinfo = ([], {})
        if builds:
            sweep, qinfo = _sweep(L.root, self.vecdir, vs, rm, shards, builds, grid, seed, fp, ctx.log)
        from .annrecall import choose
        pick = choose(sweep, thr) if sweep else {"default": None, "per_type": {}, "gate_ok": False}
        top = {"model_id": self.model_id, "vector_set": self.vecdir, "rows": rows, "dim": shards.dim,
               "coverage_parts": len(fp), "thresholds": thr, "types": {}, "tuned": {}}
        for t in types:
            keys = sorted({b["key"] for b in builds if b["type"] == t})
            best = pick["per_type"].get(t)
            top["types"][t] = {"keys": keys, "default_key": best["key"] if best else (keys[0] if keys else None)}
        for b in builds:
            mine = [r for r in sweep if r["type"] == b["type"] and r["key"] == b["key"]]
            ok = [r for r in mine if r.get("passes")]
            r = (min(ok, key=lambda r: (r["p95_ms"], mine.index(r))) if ok else
                 max(mine, key=lambda r: (r["recall_at_100"] or 0, r["recall_at_10"] or 0, -mine.index(r))) if mine
                 else None)
            if r:
                top["tuned"][f"{b['type']}/{b['key']}"] = {k: r[k] for k in ("ef_search", "nprobe", "rescore")
                                                          if r.get(k) is not None}
        best = pick["default"]
        from ..corpus.vindex import EXACT_MAX_ROWS
        if rows <= EXACT_MAX_ROWS:
            top["default"] = {"type": "flat", "key": None}
            top["best_first_stage"] = _brief(best)
        elif best:
            top["default"] = {"type": best["type"], "key": best["key"]}
            top["best_first_stage"] = _brief(best)
        else:
            top["default"] = {"type": "none", "key": None}
        top["gate"] = {"g_ann": "ok" if pick["gate_ok"] else ("fail" if sweep else "n.a."),
                       "rule": "lowest p95 among passing types, ties to the smaller RAM; none passing: best recall"}
        if builds or adir.is_dir():
            vindex.write_json(adir / "meta.json", top)
        vindex.clear_cache()
        numbers.update(sweep=sweep, queries=qinfo, default=top["default"], best_first_stage=top.get("best_first_stage"),
                       g_ann=top["gate"]["g_ann"], delta_rows=rows - min((int(b["meta"]["n"]) for b in builds),
                                                                         default=rows))
        ctx.result_extra = {"rowmap": rm, "builds": builds, "pick": pick, "shards": shards, "thr": thr}
        d = top["default"]
        if d["type"] == "flat":
            summary = f"default: flat (exact shards; {rows} rows ≤ {EXACT_MAX_ROWS})"
            if best:
                summary += (f"; best first stage: {best['type']} (recall@100 = {best['recall_at_100']:.4f}, "
                            f"p95 = {best['p95_ms']:g} ms)")
        elif d["type"] == "none":
            summary = "default: none (no first stage built)"
        else:
            summary = f"default: {best['type']} (recall@100 = {best['recall_at_100']:.4f}, p95 = {best['p95_ms']:g} ms)"
        if sweep:
            summary += "\n\nG-ANN: " + ("ok" if pick["gate_ok"] else
                                        "fail (advisory: no type passes; search uses the best-recall type)")
        return StageResult(numbers=numbers, examples=[{k: v for k, v in r.items()} for r in sweep], summary=summary,
                           params={"model_id": self.model_id, "vector_set": self.vecdir, "types": types, "grid": grid,
                                   "seed": seed, "workers": ctx.workers, "thresholds": thr,
                                   "record_queries": qinfo.get("record_queries"),
                                   "recall_rule": "distinct texts (text_sha256), tie-aware"})

    # --- checks -------------------------------------------------------------------------------

    def checks(self, ctx: Context) -> list[Check]:
        import numpy as np

        from ..corpus import vindex

        ex = getattr(ctx, "result_extra", None) or {}
        rm, shards, builds = ex.get("rowmap"), ex.get("shards"), ex.get("builds") or []
        ids = vindex._part_ids(shards.vs, shards.parts)
        mismatch = int(ids.shape[0] != rm.n) or int((ids != rm.ids).sum()) if ids.shape[0] == rm.n else \
            abs(int(ids.shape[0]) - rm.n)
        unknown = int((rm.kind == vindex.UNKNOWN_KIND).sum())
        fp = vindex.fingerprint(shards.parts)
        bad_cov = bad_rows = 0
        for b in builds:
            m = b["meta"]
            cov = m.get("coverage") or []
            bad_cov += int(fp[:len(cov)] != cov)
            f = b["dir"] / vindex.INDEX_FILE[b["type"]]
            if b["type"] == "binary":
                held = f.stat().st_size // max(1, (int(m["dim"]) + 7) // 8)
            else:
                import faiss
                held = faiss.read_index(str(f), faiss.IO_FLAG_MMAP).ntotal
            bad_rows += int(held != int(m["n"]) or int(m["n"]) != sum(c[2] for c in cov))
        checks = [Check("rowmap_id_mismatch", mismatch, 0, "=="),
                  Check("rowmap_unknown_records", unknown, 0, "=="),
                  Check("builds_not_covering_a_prefix", bad_cov, 0, "=="),
                  Check("builds_row_count_mismatch", bad_rows, 0, "==")]
        want = [(t, vindex.build_key(t, vindex._check_build(t, bp, shards.n, shards.dim)))
                for t in self._types_for(ctx.cfg, shards.n) for bp in _build_combos(t, resolve_grid(ctx.cfg))]
        have = {(b["type"], b["key"]) for b in builds}
        checks.append(Check("builds_missing", len(set(want) - have), 0, "=="))
        pick, thr = ex.get("pick") or {}, ex.get("thr") or _thresholds()
        best = pick.get("default")
        if best:
            checks += [Check("ann_recall_at_100", best["recall_at_100"], thr["ann_recall_at_100"], ">=", advisory=True),
                       Check("ann_recall_at_10", best["recall_at_10"], thr["ann_recall_at_10"], ">=", advisory=True),
                       Check("ann_p95_ms", best["p95_ms"], thr["ann_p95_ms"], "<=", advisory=True),
                       Check("ann_queries", int(best.get("queries") or 0), MIN_QUERIES, ">=", advisory=True)]
        del np
        return checks


def _thresholds() -> dict:
    from .annrecall import THRESHOLDS
    return dict(THRESHOLDS)


def _brief(r: dict | None) -> dict | None:
    if not r:
        return None
    return {k: r.get(k) for k in ("type", "key", "ef_search", "nprobe", "rescore", "recall_at_10", "recall_at_100",
                                  "p50_ms", "p95_ms", "ram_bytes", "passes")}


def _build_combos(t: str, grid: dict) -> list[dict]:
    combos = [{}]
    for k in _BUILD_KEYS[t]:
        combos = [{**c, k: v} for c in combos for v in grid[t][k]]
    return combos


def _search_combos(t: str, grid: dict) -> list[dict]:
    if t == "binary":
        return [{"rescore": r} for r in grid["binary"]["rescore"]]
    gk, pk = _SEARCH_KEY[t]
    return [{pk: v, "rescore": r} for v in grid[t][gk] for r in grid["rescore"]]


def _sweep(root: Path, vset: str, vs, rm, shards, builds: list[dict], grid: dict, seed: int, fp: list, log,
           record_count: int | None = None, combos_for=None) -> tuple[list[dict], dict]:
    """Measure every (build, search combination); reuse ``ann/<set>/recall.json`` when the builds,
    grid and coverage are the same."""
    import numpy as np

    from ..corpus import vindex
    from . import annrecall

    record_count = annrecall.RECORD_QUERIES if record_count is None else record_count
    adir = vindex.ann_dir(root, vset)
    sig = {"fingerprint": fp, "grid": grid, "seed": seed, "record_queries": record_count,
           "builds": sorted([b["type"], b["key"], (b["meta"].get("files") or {})] for b in builds)}
    old = vindex._read_json(adir / "recall.json")
    if annrecall.LATENCY_HOOK is None and old.get("signature") == json.loads(json.dumps(sig)) and old.get("rows"):
        log("recall check: reusing ann/%s/recall.json (same builds, grid and vectors)" % vset)
        return old["rows"], old.get("queries") or {}
    di = vindex.DenseIndex(root, vset, vs, shards.n, vindex.FlatShards(shards), [], rm, shards, vs.tombstones())
    qrows = annrecall.record_queries(shards.n, di.live, record_count, seed)
    Qr = shards.gather(qrows) if qrows.size else np.zeros((0, shards.dim), np.float32)
    real = annrecall.load_qvecs(root / "bench" / "sets" / "qvecs" / f"{vset}.npy", shards.dim)
    Q = Qr if real is None else np.concatenate([real, Qr])
    exclude = np.concatenate([np.full(0 if real is None else real.shape[0], -1, np.int64), qrows])
    t0 = time.monotonic()
    tscores = annrecall.truth(di.flat, Q, exclude, di.live, rm.sha8)
    log(f"recall check: exact top {annrecall.TRUTH_K} for {Q.shape[0]} queries in {time.monotonic() - t0:.1f} s")
    qinfo = {"record_queries": int(qrows.size), "real_queries": 0 if real is None else int(real.shape[0]),
             "truth_seconds": round(time.monotonic() - t0, 3)}
    rows: list[dict] = []
    for b in builds:
        stage = vindex._CLASSES[b["type"]](b["dir"], shards, b["meta"])
        combos = combos_for(b) if combos_for else _search_combos(b["type"], grid)
        got = annrecall.measure(di, stage, combos, Q, exclude, tscores, log=log)
        ram = sum(int(f.get("bytes") or 0) for f in (b["meta"].get("files") or {}).values())
        for r in got:
            r.update(ram_bytes=ram, build_seconds=b.get("build_seconds"))
        rows += got
        del stage
    vindex.write_json(adir / "recall.json", {"signature": sig, "rows": rows, "queries": qinfo,
                                             "recall_rule": annrecall.RECALL_RULE})
    return rows, qinfo


STAGE = AnnStage()


# --- compact -------------------------------------------------------------------------------------

def compact(index: str | Path, model: str, *, text_form: str = "hdr", variant: str | None = None,
            record_queries: int | None = None, log=None) -> dict:
    """Fold the delta into the vector set and the builds (see the module notes). Under the lock."""
    import numpy as np

    from ..corpus import vindex
    from ..corpus.vecstore import VecStore
    from .stage_embed import EmbedStage

    log = log or (lambda m: None)
    L = Layout(index)
    cfg = load_config(L)
    model_id = EmbedStage._spec(model).model_id
    vset = _vdir_name(model_id, text_form, variant)
    vs = VecStore(L.vectors / vset)
    if not vs.meta().get("shards"):
        raise StageError("not_found", f"no vector shards in {vs.dir}", 3)
    lock = Lock(L, "compact")
    lock.acquire()
    try:
        store = None
        db = L.root / "corpus.sqlite"
        if db.is_file():
            from ..corpus.db import open_db
            store = open_db(db)
        try:
            rm = vindex.load_rowmap(vs, **vindex.record_sources(L.root, vs, store))
        finally:
            if store is not None:
                store.close()
        parts = vs.parts()
        deltas = [p for p in parts if p["group"] == "deltas"]
        out = {"vector_set": vset, "rows_before": vs.rows_total(), "delta_parts": len(deltas), "folded_rows": 0,
               "dropped_rows": 0, "builds": []}
        if deltas:
            B = int(deltas[0]["start"])
            T = rm.n
            tomb = vs.tombstones()
            live = np.ones(T - B, dtype=bool)
            t_d = tomb[(tomb >= B) & (tomb < T)] - B
            live[t_d] = False
            live &= rm.kind[B:T] != vindex.UNKNOWN_KIND
            keep = np.nonzero(live)[0] + B
            shards = vindex.ShardSet(vs, parts)
            vecs = shards.gather(keep).astype(np.float16) if keep.size else np.zeros((0, shards.dim), np.float16)
            name = vs.next_part_name("extra")
            vs.set_tombstones(tomb[tomb < B])
            vs.fold_deltas(name, rm.ids[keep], vecs, [p["name"] for p in deltas])
            new_parts = vs.parts()
            nfp = vindex.fingerprint(new_parts)
            sl = np.concatenate([np.arange(B), keep]).astype(np.int64)
            rm2 = vindex.RowMap(rm.ids[sl], rm.kind[sl], rm.paper[sl], rm.sha8[sl], rm.kinds, rm.papers, nfp)
            rm2 = vindex.build_rowmap(rm2.ids, [_rowmap_info(rm2)], nfp)  # papers renumbered by first row
            rm2.save(vs.dir / "rowmap.npz")
            out.update(folded_rows=int(keep.size), dropped_rows=int((T - B) - keep.size), extra_part=name)
            log(f"folded {keep.size} delta rows into {name} ({(T - B) - keep.size} tombstoned rows dropped)")
            rm = rm2
        shards = vindex.ShardSet(vs)
        adir = vindex.ann_dir(L.root, vset)
        top = vindex._read_json(adir / "meta.json")
        seed = int(cfg.get("seed") or DEFAULT_SEED)
        builds = []
        for mp in sorted(adir.glob("*/*/meta.json")) if adir.is_dir() else []:
            m = vindex._read_json(mp)
            t, d = m.get("type"), mp.parent
            if t not in TYPES:
                continue
            built_n = int(m.get("built_n") or m.get("n") or 0)
            if shards.n >= 2 * max(1, built_n) and t != "binary":
                log(f"{t}/{m['key']}: the set has doubled since the build ({built_n} → {shards.n}): rebuilding")
                m = vindex.build_first_stage(t, shards, d, m.get("params") or {}, seed=seed, log=log)
                action = "rebuilt"
            elif int(m["n"]) < shards.n:
                m = vindex.add_rows(t, d, shards)
                action = "added"
            else:
                action = "current"
            builds.append({"type": t, "key": m["key"], "dir": d, "meta": m, "action": action})
        if builds:
            grid = resolve_grid(cfg)
            tuned = top.get("tuned") or {}

            def combos_for(b):
                tv = tuned.get(f"{b['type']}/{b['key']}") or {}
                return [dict(tv)] if tv else _search_combos(b["type"], grid)[:1]

            fp = vindex.fingerprint(shards.parts)
            rows, _ = _sweep(L.root, vset, vs, rm, shards, builds, grid, seed, fp, log,
                             record_count=record_queries, combos_for=combos_for)
            thr = {**_thresholds(), **{k: v for k, v in (cfg.get("gates") or {}).items() if k in _thresholds()}}
            for b in builds:
                r = next((r for r in rows if r["type"] == b["type"] and r["key"] == b["key"]), None)
                ok = bool(r) and r["recall_at_100"] >= thr["ann_recall_at_100"] and \
                    r["recall_at_10"] >= thr["ann_recall_at_10"]
                if not ok and b["action"] != "rebuilt" and b["type"] != "binary":
                    log(f"{b['type']}/{b['key']}: recall below the floor after adding rows: rebuilding")
                    b["meta"] = vindex.build_first_stage(b["type"], shards, b["dir"], b["meta"].get("params") or {},
                                                         seed=seed, log=log)
                    b["action"] = "rebuilt"
                out["builds"].append({"type": b["type"], "key": b["key"], "action": b["action"],
                                      "n": int(b["meta"]["n"]),
                                      "recall_at_10": r and r["recall_at_10"], "recall_at_100": r and r["recall_at_100"]})
            if top:
                top["rows"] = shards.n
                top["coverage_parts"] = len(shards.parts)
                top["after_compact"] = out["builds"]
                vindex.write_json(adir / "meta.json", top)
        man_name = f"{NAME}.{vset}"
        man = load_manifest(L, man_name)
        if man is not None:
            from .layout import write_json_atomic
            from .stages import file_sha256
            for b in builds:
                p = b["dir"] / "meta.json"
                man.setdefault("shards", {})[f"{b['type']}/{b['key']}"] = {"status": "done", "sha256": file_sha256(p),
                                                                          "n": int(b["meta"]["n"])}
            write_json_atomic(L.manifest(man_name), man)
        vindex.clear_cache()
        out["rows_after"] = vs.rows_total()
        out["delta_rows_after"] = sum(int(p["n"]) for p in vs.parts() if p["group"] == "deltas")
        return out
    finally:
        lock.release()


def _rowmap_info(rm):
    """One info batch that reproduces a row map's records (for renumbering after a fold)."""
    ids = [rm.chunk_id(i) for i in range(rm.n)]
    pids = [rm.papers[p] if p >= 0 else "" for p in rm.paper.tolist()]
    kinds = [rm.kinds[k] if k != 255 else "\x00unknown" for k in rm.kind.tolist()]
    shas = [f"{int(s):016x}" for s in rm.sha8.tolist()]
    keep = [i for i in range(rm.n) if rm.kind[i] != 255]
    return [ids[i] for i in keep], [pids[i] for i in keep], [kinds[i] for i in keep], [shas[i] for i in keep]
