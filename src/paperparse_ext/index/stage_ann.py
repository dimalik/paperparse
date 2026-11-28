"""S9 ``ann``: first-stage indexes over a vector set, the recall check against exact search, the
default first stage (design §4.4, gate G-ANN; PKG-174).

``run ann --model ID [--types hnsw,binary,ivfpq] [--text-form FORM] [--variant NAME] [--dims N] [--int8] [--redo]``
or ``run ann --adopted [--types …]`` (PKG-20261128-188: model, text form, width and int8 of ``index.json:
sweeps_adopted`` through ``index.adopted``; a given option that disagrees is exit 2).

A derived vector set (``--dims`` / ``--int8``, or an adopted width / int8) is ``vectors/<dir>@<dims>[.i8]/``, written by
the ``derive`` stage: the instance ``ann.<dir>@<dims>[.i8]`` needs a passing, current ``derive.<that set>`` (exit 2,
``needs`` / ``stale``, otherwise), hashes its shards instead of the embed shards, and records the resolved ``dims`` /
``int8`` in its manifest (never the flag ``adopted``), so it is rebuilt from the manifest alone.

One run per vector set (``INSTANCES``, like ``embed``): the instance ``ann.<dir>`` reads
``vectors/<dir>/`` (the ``embed.<dir>`` instance must have passed) and writes ``ann/<dir>/``. Without
``--model`` the model is ``index.json: ann.model`` or the only entry of ``embedders``. Operator-facing
names (framework instance rule): report ``reports/ann.<dir>.{json,md}``, log ``logs/ann.<dir>.log``,
manifest ``state/ann.<dir>.json``.

- **Row map:** ``vectors/<dir>/rowmap.npz``: shard rows from the chunk shards, delta / extra rows
  from their own ``.rows.npy`` (rebuilt from the parts, also after ``--redo``: same bytes).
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
- **Recall check:** ``annrecall`` (symmetric, distinct texts, tie-aware; latency at production depth;
  open cost per build). The sweep table (one row per type and parameter) is the report's examples
  and ``numbers.sweep``; ``ann/<dir>/meta.json`` records the default, the tuned search parameters per
  build, the gate and the ranking rule (``index.json: ann.resident`` = true: p95 only; else p95 +
  open_ms); ``ann/<dir>/recall.json`` keeps the table with a content signature (vectors, tombstones,
  row-map text hashes, real query vectors, builds' files, effective combinations) and is reused only
  when that signature is unchanged.
- A rerun builds nothing that exists, is intact and covers the vectors; ``--redo`` removes
  ``ann/<dir>/`` and the row map first. Build seconds go to ``build-info.json`` (not hashed); the
  binary codes are a pure function of the vectors (byte-identical across runs).

Checks — blocking (correctness): the row map file on disk matches the parts (ids in row order,
fingerprint) and knows every record; every requested build exists, is intact (file sizes), covers a
prefix of the vector set and holds as many rows as it says. Advisory (measurements, G-ANN):
recall@100 ≥ 0.95, recall@10 ≥ 0.97 and p95 ≤ 120 ms for the chosen type; at least 1 000 queries. A
failed G-ANN warns (exit 0): search still works with the best-recall type and the report says so.
``verify --stage ann.<dir>`` re-hashes every file a build lists in its ``meta.json: files``.

``paperparse-index compact --model ID``: folds the delta (``delta-*`` parts written by
``paperparse-corpus embed``) into an ``extra-NNNN`` part (tombstoned delta rows dropped; parts and
tombstones switch in one ``meta.json`` write), rewrites the row map, and brings every build up to
date by its coverage fingerprint: a build whose coverage is still a prefix gets the new rows added
(rebuilt when the set has doubled since it was built), any other build is rebuilt (binary codes
rewritten). Then the recall check runs again over the whole grid, tuned parameters, default and gate
are refreshed (a build whose best combination now fails the recall floors is rebuilt once and
measured again), and the instance manifest is updated.

**Sweep grids (S-N, PKG-188 review E12).** ``sweep_index.ann_grid`` runs the grid of a first-stage sweep as its own
instance ``ann.<dir>+sn`` (option ``sweep_grid``, CLI ``--sweep-grid JSON``): the grid comes from the option, never
from ``index.json: ann_grid``, so the plain instance ``ann.<dir>`` (3.7 / 5.7) stays current. Both write their builds
into the same ``ann/<dir>/<type>/<key>/`` directories (a build is a pure function of the vectors and its parameters;
an existing intact one is reused, never rewritten); the sweep instance's table and decision go to
``ann/<dir>/recall.sn.json`` and ``ann/<dir>/meta.sn.json``, so search's default (``ann/<dir>/meta.json``) stays the
plain instance's. ``--redo`` of the sweep instance removes only those two files.

**The released tuned build (``--adopted`` on a ``--sample-of`` build; PKG-188 re-check).** The plain instance also
builds the first stage the full release's defaults name — ``sample_of.defaults.first_stage`` with
``params.ann_key`` (``hnsw`` ``M<m>-efc<e>``, ``ivfpq`` ``nlist<n>-m<m>``, ``binary`` ``sign``), when those defaults
name this vector set — so the sample's release finds the build its inherited ``ann_key`` names. It enters the input
hash (``instance.adopted_build``) only when it is not a combination of ``GRID_DEFAULTS`` (the default case is
unchanged). An IVF list count above what the sample's rows allow is clamped (``vindex.resolve_nlist``, at most the
rows): the clamped build is made and ``ann/<dir>/meta.json: adopted_build`` records ``adopted_key`` and
``built_key``; the release reports the difference (advisory on a sample: "clamped for sample size"). Only the full
release's defaults are read, never this build's own sweep state: on a full build the S-N sweep instance builds the
tuned key, and reading the state would make the plain instance stale after every S-N adoption.

**Recorded files.** Besides every build (``<type>/<key>``), an instance records ``rowmap.npz``
(``vectors/<dir>/rowmap.npz``), its recall table and its decision file (``recall.json`` / ``meta.json``, or the
``.sn`` pair) as shards, so ``verify`` notices a removed or changed row map (``run derive --redo`` no longer removes
it: derive's outputs are its own files).

Input hash: the ``embed.<dir>`` shards, ``ann_grid`` (the plain instance) or the sweep grid, ``ann`` and the instance
options (model, form, variant, types). Code hash: this module plus ``VECTORS_FORMAT`` and ``ANN_FORMAT`` (``corpus/vindex.py``,
``index/annrecall.py``). FAISS and NumPy are imported inside functions.
"""

from __future__ import annotations

import copy
import hashlib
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
    options = ("model", "types", "text_form", "variant", "dims", "int8", "adopted", "sweep_grid")
    sweep_grid: dict | None = None
    adopted_build: dict | None = None
    SWEEP_TAG = "sn"

    model_id: str | None = None
    text_form = "hdr"
    variant: str | None = None
    dims: int | None = None
    int8 = False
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

    def _resolve(self, options: dict, cfg: dict) -> dict:
        """``{model, text_form, variant, dims, int8}``: ``--adopted`` from ``index.json`` (``stage_derive.resolve``),
        else the options (the model of ``_model``; a width equal to the native one is no cut)."""
        from .stage_derive import resolve
        if options.get("adopted"):
            return resolve(options, cfg)
        model = self._model(options, cfg)
        return resolve({**options, "model": model}, cfg)

    @staticmethod
    def _sweep_grid(v) -> dict | None:
        """The ``sweep_grid`` option (a dict, or its JSON text from the command line), checked as an ``ann_grid``."""
        if v in (None, "", {}):
            return None
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except ValueError as e:
                raise StageError("usage", f"--sweep-grid is not JSON: {e}", EXIT_USAGE)
        resolve_grid({"ann_grid": v})
        return json.loads(json.dumps(v, sort_keys=True))

    def grid(self, cfg: dict) -> dict:
        """The effective grid: the sweep grid of a ``+sn`` instance, else ``index.json: ann_grid``."""
        return resolve_grid({"ann_grid": self.sweep_grid}) if self.sweep_grid else resolve_grid(cfg)

    @property
    def files(self) -> tuple[str, str]:
        """``(recall table, decision)`` file names under ``ann/<dir>/``."""
        return ("recall.sn.json", "meta.sn.json") if self.sweep_grid else ("recall.json", "meta.json")

    def validate_options(self, options: dict, cfg: dict) -> None:
        self._resolve(options, cfg)
        _types_option(options.get("types"))
        if self._sweep_grid(options.get("sweep_grid")) is None:
            resolve_grid(cfg)
        _ann_cfg(cfg)

    def instance(self, options: dict, cfg: dict) -> "AnnStage":
        r = self._resolve(options, cfg)
        st = copy.copy(self)
        st.model_id = r["model"]
        st.text_form = r["text_form"] or "hdr"
        st.variant = r["variant"] or None
        st.dims, st.int8 = r["dims"], bool(r["int8"])
        st.types = _types_option(options.get("types"))
        st.vecdir = _vdir_name(st.model_id, st.text_form, st.variant) + (f"@{st.dims}" if st.dims else "") + \
            (".i8" if st.int8 else "")
        st.sweep_grid = self._sweep_grid(options.get("sweep_grid"))
        st.adopted_build = None
        if (options.get("adopted") or options.get("adopted_build")) and not st.sweep_grid:
            st.adopted_build = _released_build(cfg, st.vecdir)
        st.name = f"{NAME}.{st.vecdir}" + (f"+{self.SWEEP_TAG}" if st.sweep_grid else "")
        st.variant_of = NAME
        st.instance_options = {"model": st.model_id, "text_form": st.text_form, "variant": st.variant,
                               "types": ",".join(st.types) or None}
        if st.derived:  # the resolved form (never the flag ``adopted``): load_stage rebuilds the same instance
            st.instance_options.update(dims=st.dims, int8=st.int8 or None)
        if st.sweep_grid:
            st.instance_options["sweep_grid"] = st.sweep_grid
        if st.adopted_build:  # resolved again from index.json when the manifest rebuilds the instance
            st.instance_options["adopted_build"] = st.adopted_build
        return st

    @property
    def derived(self) -> bool:
        return bool(self.dims or self.int8)

    def config_needs(self, cfg: dict) -> list[str]:
        """``derive`` only when ``index.json`` requires this set's derive instance (the adopted form); any other
        derived set is checked by ``preflight`` against its own ``derive.<dir>`` alone, so an unrelated stale or
        failed derive instance never blocks it (review E3)."""
        if not self.derived:
            return []
        from .stage_derive import STAGE as DERIVE
        return ["derive"] if f"derive.{self.vecdir}" in DERIVE.required_instances(cfg) else []

    def required_instances(self, cfg: dict) -> list[str]:
        """One ``ann.<dir>`` per ``index.json: embedders`` entry (as for ``embed``): the adopted embedder's on the
        adopted vector set (``index.adopted``; its ``hdr`` set without an adoption), every other entry's ``hdr`` set."""
        from ..corpus import models
        from . import adopted as A
        try:
            ad, aset = A.build_settings(cfg), A.vector_set(cfg)
        except ValueError:
            ad, aset = {"embedder": None}, None
        out = []
        for m in cfg.get("embedders") or []:
            try:
                mid = models.spec(m).model_id
            except ValueError:
                out.append(f"{NAME}.{m}")
                continue
            out.append(f"{NAME}.{aset}" if mid == ad["embedder"] and aset else
                       f"{NAME}.{_vdir_name(mid, 'hdr', None)}")
        if aset and f"{NAME}.{aset}" not in out:
            out.insert(0, f"{NAME}.{aset}")
        return out

    @property
    def embed_instance(self) -> str:
        """The stage whose shards this instance reads: ``embed.<dir>``, or ``derive.<dir>`` for a derived set."""
        return f"{'derive' if self.derived else 'embed'}.{self.vecdir}"

    def inputs(self, ctx: Context) -> dict:
        ins = {"config": {k: ctx.cfg.get(k) for k in self.config_keys}, "needs": {}}
        man = load_manifest(ctx.layout, self.embed_instance) or {}
        ins["needs"][self.embed_instance] = {k: {"sha256": v.get("sha256"), "n": v.get("n")}
                                             for k, v in sorted((man.get("shards") or {}).items())}
        if self.model_id:
            ins["instance"] = {"model": self.model_id, "text_form": self.text_form, "variant": self.variant,
                               "types": list(self.types)}
            if self.derived:  # absent for an embedded set (R2)
                ins["instance"]["vector_form"] = {"dims": self.dims, "int8": self.int8}
        if self.sweep_grid:  # the sweep instance: its own grid, never index.json's
            ins["config"]["ann_grid"] = None
            ins["instance"]["sweep_grid"] = self.sweep_grid
        ab = self.adopted_build
        if ab and ab["params"] not in _build_combos(ab["type"], GRID_DEFAULTS):  # absent in the default case
            ins["instance"]["adopted_build"] = ab
        return ins

    def preflight(self, layout, cfg: dict, options: dict) -> None:
        """A derived set: its own ``derive`` instance must have passed and be current (the framework checks the
        ``derive`` instances ``index.json`` requires; this one may be another)."""
        if not self.derived:
            return
        from .stages import stage_current
        if not manifest_passes(load_manifest(layout, self.embed_instance)):
            raise StageError("needs", f"{self.embed_instance} has not passed; run derive first (run derive --index "
                                      f"{layout.root} --adopted, or with --model / --dims / --int8)", EXIT_USAGE,
                             missing=[self.embed_instance])
        ok, why = stage_current(layout, cfg, self.embed_instance)
        if not ok:
            raise StageError("stale", why, EXIT_USAGE, stale=self.embed_instance)

    def outputs(self, ctx):
        if not self.model_id:
            return []
        if self.sweep_grid:  # the shared builds and row map belong to the plain instance's redo
            return [ctx.layout.root / "ann" / self.vecdir / f for f in self.files]
        return [ctx.layout.root / "ann" / self.vecdir, ctx.layout.vectors / self.vecdir / "rowmap.npz"]

    def shard_sha256(self, ctx, name):
        """A build ``<type>/<key>``: the sha256 of its ``meta.json`` when every file it lists still has
        the recorded sha256 and size; else a ``mismatch:`` value naming the file (verify fails). ``rowmap.npz``,
        the recall table and the decision file: their own sha256 (None when missing)."""
        if name == "rowmap.npz":
            p = ctx.layout.vectors / self.vecdir / name
        elif "/" not in name:
            p = ctx.layout.root / "ann" / self.vecdir / name
        else:
            return _build_sha(ctx.layout.root / "ann" / self.vecdir / name)
        return _file_sha(p) if p.is_file() else None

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
        _READ.clear()  # one read per build per run, never across runs
        emb = load_manifest(L, self.embed_instance)
        if not manifest_passes(emb):
            what = "derive" if self.derived else "embed"
            raise StageError("needs", f"{self.embed_instance} has not passed; run {what} --model {self.model_id} first",
                             EXIT_USAGE, missing=[self.embed_instance])
        vdir = L.vectors / self.vecdir
        vs = VecStore(vdir)
        if not vs.meta().get("shards"):
            raise StageError("needs", f"no vector shards in {vdir}", EXIT_USAGE)
        grid = self.grid(ctx.cfg)
        seed = int(ctx.cfg.get("seed") or DEFAULT_SEED)
        paths = self._chunk_paths(L)
        rm = _load_rowmap(L, vs, base_paths=paths)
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

        def one(t, eff):
            key = vindex.build_key(t, eff)
            d = adir / t / key
            meta = vindex._read_json(d / "meta.json")
            if meta and meta.get("coverage") == fp and _intact(t, d, meta) is None:
                numbers["reused"].append(f"{t}/{key}")
                secs = vindex._read_json(d / "build-info.json").get("seconds")
            else:
                meta, secs = _build(t, shards, d, eff, seed, ctx.log, ctx.workers)
                numbers["built_now"].append(f"{t}/{key}")
            ctx.record_shard(f"{t}/{key}", self.shard_sha256(ctx, f"{t}/{key}"), int(meta["n"]))
            builds.append({"type": t, "key": key, "dir": d, "meta": meta, "build_seconds": secs})
            return key
        for t in types:
            for bp in _build_combos(t, grid):
                one(t, vindex._check_build(t, bp, rows, shards.dim))
        extra_top, mtypes = None, list(types)
        ab = self.adopted_build
        if ab:  # the released tuned build (module notes), clamped to the rows when it must be
            t, bp = ab["type"], dict(ab["params"])
            if t == "ivfpq" and rows < 2_000_000:  # at most ≈ 4 √n lists, and never more lists than rows
                cap = vindex.resolve_nlist(rows)
                if cap > rows:
                    cap = 1 << max(0, rows.bit_length() - 1)  # the largest power of two ≤ the rows
                bp["nlist"] = min(int(bp["nlist"]), cap)
            eff = vindex._check_build(t, bp, rows, shards.dim)
            key = vindex.build_key(t, eff)
            if not any(b["type"] == t and b["key"] == key for b in builds):
                one(t, eff)
            if t not in mtypes:
                mtypes.append(t)
            extra_top = {"adopted_build": {"type": t, "adopted_key": ab["key"], "built_key": key,
                                           "clamped": key != ab["key"]}}
            ctx.log(f"released tuned build {t}/{ab['key']}" + (f" (clamped for {rows} rows: {t}/{key})"
                                                                if key != ab["key"] else ""))
        top, pick, sweep, qinfo = _measure_and_choose(L.root, self.vecdir, self.model_id, ctx.cfg, vs, rm, shards,
                                                      builds, mtypes, grid, seed, ctx.log, files=self.files,
                                                      extra_top=extra_top)
        for f in ("rowmap.npz", *self.files):  # the row map, the table and the decision travel with the builds
            sha = self.shard_sha256(ctx, f)
            if sha is not None:
                ctx.record_shard(f, sha, rows)
        numbers.update(sweep=sweep, queries=qinfo, default=top["default"], best_first_stage=top.get("best_first_stage"),
                       g_ann=top["gate"]["g_ann"], rule=top["gate"]["rule"],
                       delta_rows=rows - min((int(b["meta"]["n"]) for b in builds), default=rows))
        ctx.result_extra = {"rowmap": rm, "builds": builds, "pick": pick, "shards": shards, "thr": top["thresholds"]}
        return StageResult(numbers=numbers, examples=[dict(r) for r in sweep], summary=_summary(top, pick, sweep, rows),
                           params={"model_id": self.model_id, "vector_set": self.vecdir, "types": types, "grid": grid,
                                   "seed": seed, "workers": ctx.workers, "thresholds": top["thresholds"],
                                   "record_queries": qinfo.get("record_queries"), "rule": top["gate"]["rule"],
                                   "resident": _ann_cfg(ctx.cfg).get("resident", False),
                                   "recall_rule": "symmetric, distinct texts (text_sha256), tie-aware"})

    # --- checks -------------------------------------------------------------------------------

    def checks(self, ctx: Context) -> list[Check]:
        import numpy as np

        from ..corpus import vindex

        ex = getattr(ctx, "result_extra", None) or {}
        rm, shards, builds = ex.get("rowmap"), ex.get("shards"), ex.get("builds") or []
        ids = vindex._part_ids(shards.vs, shards.parts)
        fp = vindex.fingerprint(shards.parts)
        disk = vindex.RowMap.load(shards.vs.dir / "rowmap.npz")  # what readers will open, not the object in hand
        if disk is None:
            rm_bad = int(ids.shape[0]) or 1
        elif disk.n != ids.shape[0] or disk.fingerprint != fp:
            rm_bad = abs(disk.n - int(ids.shape[0])) or 1
        else:
            rm_bad = int((disk.ids != ids).sum())
        unknown = int((rm.kind == vindex.UNKNOWN_KIND).sum())
        bad_cov = bad_rows = 0
        for b in builds:
            m = b["meta"]
            cov = m.get("coverage") or []
            bad_cov += int(fp[:len(cov)] != cov)
            bad_rows += int(_intact(b["type"], b["dir"], m) is not None or int(m["n"]) != sum(c[2] for c in cov))
        checks = [Check("rowmap_file_mismatch", rm_bad, 0, "=="),
                  Check("rowmap_unknown_records", unknown, 0, "=="),
                  Check("builds_not_covering_a_prefix", bad_cov, 0, "=="),
                  Check("builds_damaged_or_row_count_mismatch", bad_rows, 0, "==")]
        want = [(t, vindex.build_key(t, vindex._check_build(t, bp, shards.n, shards.dim)))
                for t in self._types_for(ctx.cfg, shards.n) for bp in _build_combos(t, self.grid(ctx.cfg))]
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


# --- shared by run and compact ---------------------------------------------------------------------

_KEY_RE = {"hnsw": (r"M(\d+)-efc(\d+)", ("M", "efConstruction")), "ivfpq": (r"nlist(\d+)-m(\d+)", ("nlist", "m")),
           "binary": (r"sign", ())}


def parse_build_key(t: str, key: str) -> dict | None:
    """The build parameters of a build key (the inverse of ``vindex.build_key``), None when it is not one."""
    import re
    if t not in _KEY_RE or not isinstance(key, str):
        return None
    pat, names = _KEY_RE[t]
    m = re.fullmatch(pat, key)
    return {n: int(v) for n, v in zip(names, m.groups())} if m else None


def _released_build(cfg: dict, vecdir: str) -> dict | None:
    """``{type, key, params}`` of the tuned first stage the full release's defaults name for ``vecdir``
    (``sample_of.defaults``: ``first_stage`` [``/key``] and ``params.ann_key``); None otherwise."""
    so = cfg.get("sample_of") if isinstance(cfg.get("sample_of"), dict) else {}
    d = so.get("defaults") if isinstance(so.get("defaults"), dict) else {}
    fs = d.get("first_stage")
    if not isinstance(fs, str):
        return None
    t, _, key = fs.partition("/")
    key = key or (d.get("params") or {}).get("ann_key")
    if t not in TYPES or not key:
        return None
    from .release import default_vector_set
    if default_vector_set(d) != vecdir:
        return None
    params = parse_build_key(t, key)
    return {"type": t, "key": key, "params": params} if params is not None else None


def _ann_cfg(cfg: dict) -> dict:
    a = cfg.get("ann")
    if a is None:
        return {}
    if not isinstance(a, dict) or set(a) - {"model", "types", "resident"}:
        raise StageError("usage", "index.json ann must be an object with keys model, types, resident", EXIT_USAGE)
    if a.get("types") is not None:
        _types_option(a["types"])
    if "resident" in a and not isinstance(a["resident"], bool):
        raise StageError("usage", "index.json ann.resident must be true or false", EXIT_USAGE)
    return a


def _thresholds() -> dict:
    from .annrecall import THRESHOLDS
    return dict(THRESHOLDS)


def _gate_thresholds(cfg: dict) -> dict:
    g = cfg.get("gates") or {}
    return {k: (g[k] if isinstance(g.get(k), (int, float)) and not isinstance(g.get(k), bool) else v)
            for k, v in _thresholds().items()}


def _file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _build_sha(d: Path) -> str | None:
    from ..corpus import vindex
    mp = d / "meta.json"
    if not mp.is_file():
        return None
    meta = vindex._read_json(mp)
    for name, info in (meta.get("files") or {}).items():
        p = d / name
        if not p.is_file():
            return f"mismatch:{name} missing"
        if p.stat().st_size != int(info.get("bytes", -1)) or _file_sha(p) != info.get("sha256"):
            return f"mismatch:{name}"
    return _file_sha(mp)


_READ: dict = {}  # (file, size, recorded sha256) → (ntotal, width, error): one read per build per run


def _intact(t: str, d: Path, meta: dict) -> str | None:
    """Why a build cannot be reused or opened (cheap: sizes and row counts, no file hashing), or None."""
    from ..corpus import vindex
    why = vindex.check_build_files(d, meta)
    if why:
        return why
    f = d / vindex.INDEX_FILE[t]
    if t == "binary":
        nb = (int(meta["dim"]) + 7) // 8
        return None if f.stat().st_size == int(meta["n"]) * nb else "codes.bin size does not match n"
    key = (str(f), f.stat().st_size, (meta.get("files") or {}).get(f.name, {}).get("sha256"))
    if key not in _READ:  # read once per run (an HNSW file is read whole): reuse check, then checks()
        import faiss
        try:
            ix = faiss.read_index(str(f), faiss.IO_FLAG_MMAP)
            _READ[key] = (int(ix.ntotal), int(ix.d), None)
            del ix
        except RuntimeError as e:  # FAISS validates what it reads (e.g. HNSW neighbour ids)
            _READ[key] = (None, None, f"unreadable: {str(e)[:200]}")
    nt, d, err = _READ[key]
    if err:
        return err
    return None if nt == int(meta["n"]) and d == int(meta["dim"]) else "ntotal / width mismatch"


def _build(t, shards, d, params, seed, log, workers) -> tuple[dict, float]:
    from ..corpus import vindex
    t0 = time.monotonic()
    for k in [k for k in _READ if Path(k[0]).parent == Path(d)]:  # this build's file is about to change
        del _READ[k]
    meta = vindex.build_first_stage(t, shards, d, params, seed=seed, log=log)
    secs = round(time.monotonic() - t0, 3)
    vindex.write_json(d / "build-info.json", {"seconds": secs, "workers": workers})
    log(f"built {t}/{meta['key']} in {secs} s")
    return meta, secs


def _load_rowmap(L: Layout, vs, base_paths=None):
    from ..corpus import vindex
    store = None
    if (L.root / "corpus.sqlite").is_file():
        from ..corpus.db import open_db
        store = open_db(L.root / "corpus.sqlite")
    try:
        src = vindex.record_sources(L.root, vs, store)
        if base_paths:
            src["base_source"] = lambda: iter_chunk_info_from_shards(base_paths)
        return vindex.load_rowmap(vs, **src)
    finally:
        if store is not None:
            store.close()


def _brief(r: dict | None) -> dict | None:
    if not r:
        return None
    return {k: r.get(k) for k in ("type", "key", "ef_search", "nprobe", "rescore", "recall_at_10", "recall_at_100",
                                  "p50_ms", "p95_ms", "open_ms", "rank_ms", "ram_bytes", "passes")}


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


def _digest_file(p: Path) -> str | None:
    try:
        return _file_sha(p)
    except OSError:
        return None


def _sweep(root: Path, vset: str, vs, rm, shards, builds: list[dict], grid: dict, seed: int, fp: list, log,
           record_count: int | None = None, recall_file: str = "recall.json") -> tuple[list[dict], dict]:
    """Measure every (build, search combination); reuse ``ann/<set>/recall.json`` only when its content
    signature is unchanged (vectors, tombstones, row-map text hashes, real queries, builds, combinations)."""
    import numpy as np

    from ..corpus import vindex
    from . import annrecall

    record_count = annrecall.RECORD_QUERIES if record_count is None else record_count
    adir = vindex.ann_dir(root, vset)
    qpath = root / "bench" / "sets" / "qvecs" / f"{vset}.npy"
    tomb = vs.tombstones()
    sig = {"fingerprint": fp, "seed": seed, "record_queries": record_count, "rule": annrecall.RECALL_RULE,
           "tombstones": hashlib.sha256(tomb.tobytes()).hexdigest(), "rowmap_text": rm.text_digest(),
           "qvecs": _digest_file(qpath),
           "builds": sorted([b["type"], b["key"], (b["meta"].get("files") or {}), _search_combos(b["type"], grid)]
                            for b in builds)}
    old = vindex._read_json(adir / recall_file)
    if annrecall.LATENCY_HOOK is None and annrecall.OPEN_HOOK is None and old.get("signature") == json.loads(json.dumps(sig)) and old.get("rows"):
        log("recall check: reusing ann/%s/%s (same signature)" % (vset, recall_file))
        return old["rows"], old.get("queries") or {}
    di = vindex.DenseIndex(root, vset, vs, shards.n, vindex.FlatShards(shards), [], rm, shards, tomb)
    qrows = annrecall.record_queries(shards.n, di.live, record_count, seed)
    Qr = shards.gather(qrows) if qrows.size else np.zeros((0, shards.dim), np.float32)
    real = annrecall.load_qvecs(qpath, shards.dim)
    n_real = 0 if real is None else int(real.shape[0])
    Q = Qr if real is None else np.concatenate([real, Qr])
    exclude = np.concatenate([np.full(n_real, -1, np.int64), qrows])
    t0 = time.monotonic()
    tscores = annrecall.truth(di.flat, Q, exclude, di.live, rm.sha8)
    qinfo = {"record_queries": int(qrows.size), "real_queries": n_real, "truth_seconds": round(time.monotonic() - t0, 3),
             "truth_short": int(sum(1 for t in tscores if len(t) < annrecall.TRUTH_K))}
    log(f"recall check: exact truth for {Q.shape[0]} queries in {qinfo['truth_seconds']} s "
        f"({qinfo['truth_short']} with fewer than {annrecall.TRUTH_K} distinct texts)")
    rows: list[dict] = []
    for b in builds:
        r0, t1 = annrecall.rss_mb(), time.perf_counter()
        stage = vindex.open_stage(b["type"], b["dir"], shards, b["meta"])
        open_ms, open_rss = round((time.perf_counter() - t1) * 1000, 3), round(annrecall.rss_mb() - r0, 1)
        if annrecall.OPEN_HOOK is not None:
            open_ms = annrecall.OPEN_HOOK(b["type"], b.get("key"), open_ms)
        got = annrecall.measure(di, stage, _search_combos(b["type"], grid), Q, exclude, tscores, n_real=n_real, log=log)
        ram = sum(int(f.get("bytes") or 0) for f in (b["meta"].get("files") or {}).values())
        for r in got:
            r.update(ram_bytes=ram, build_seconds=b.get("build_seconds"), open_ms=open_ms, open_rss_mb=open_rss)
        rows += got
        del stage
    vindex.write_json(adir / recall_file, {"signature": sig, "rows": rows, "queries": qinfo,
                                             "recall_rule": annrecall.RECALL_RULE})
    return rows, qinfo


def _measure_and_choose(root: Path, vset: str, model_id: str, cfg: dict, vs, rm, shards, builds, types, grid, seed,
                        log, record_count=None, files: tuple[str, str] = ("recall.json", "meta.json"),
                        extra_top: dict | None = None):
    """Sweep, choose, write ``ann/<set>/meta.json``. Returns ``(top, pick, sweep, qinfo)``."""
    from ..corpus import vindex
    from .annrecall import choose, rule_name

    fp = vindex.fingerprint(shards.parts)
    thr = _gate_thresholds(cfg)
    resident = bool(_ann_cfg(cfg).get("resident", False))
    sweep, qinfo = _sweep(root, vset, vs, rm, shards, builds, grid, seed, fp, log, record_count,
                          recall_file=files[0]) if builds else ([], {})
    pick = choose(sweep, thr, resident=resident) if sweep else {"default": None, "per_type": {}, "gate_ok": False,
                                                              "rule": None}
    rule = pick.get("rule") or rule_name(resident)
    top = {"model_id": model_id, "vector_set": vset, "rows": shards.n, "dim": shards.dim, "coverage_parts": len(fp),
           "thresholds": thr, "types": {}, "tuned": {}}
    for t in types:
        keys = sorted({b["key"] for b in builds if b["type"] == t})
        best = pick["per_type"].get(t)
        top["types"][t] = {"keys": keys, "default_key": best["key"] if best else (keys[0] if keys else None)}
    for b in builds:
        mine = [r for r in sweep if r["type"] == b["type"] and r["key"] == b["key"]]
        sub = choose([dict(r) for r in mine], thr, resident=resident)["default"] if mine else None
        if sub:
            top["tuned"][f"{b['type']}/{b['key']}"] = {k: sub[k] for k in ("ef_search", "nprobe", "rescore")
                                                      if sub.get(k) is not None}
    best = pick["default"]
    if shards.n <= vindex.EXACT_MAX_ROWS:
        top["default"] = {"type": "flat", "key": None}
        top["best_first_stage"] = _brief(best)
    elif best:
        top["default"] = {"type": best["type"], "key": best["key"]}
        top["best_first_stage"] = _brief(best)
    else:
        top["default"] = {"type": "none", "key": None}
    top["gate"] = {"g_ann": "ok" if pick["gate_ok"] else ("fail" if sweep else "n.a."), "rule": rule,
                   "choice": "lowest rank_ms among passing types, ties to the smaller RAM; none passing: best recall"}
    top.update(extra_top or {})
    vindex.write_json(vindex.ann_dir(root, vset) / files[1], top)  # the decision is recorded even without builds
    vindex.clear_cache()
    return top, pick, sweep, qinfo


def _summary(top, pick, sweep, rows) -> str:
    from ..corpus.vindex import EXACT_MAX_ROWS
    d, best = top["default"], pick["default"]
    if d["type"] == "flat":
        s = f"default: flat (exact shards; {rows} rows ≤ {EXACT_MAX_ROWS})"
        if best:
            s += (f"; best first stage: {best['type']} (recall@100 = {best['recall_at_100']:.4f}, "
                  f"p95 = {best['p95_ms']:g} ms, open = {best.get('open_ms') or 0:g} ms)")
    elif d["type"] == "none":
        s = "default: none (no first stage built)"
    else:
        s = (f"default: {best['type']} (recall@100 = {best['recall_at_100']:.4f}, p95 = {best['p95_ms']:g} ms, "
             f"open = {best.get('open_ms') or 0:g} ms)")
    if sweep:
        s += f"\n\nranking rule: {top['gate']['rule']}"
        s += ("\n\nopen_ms / open_rss_mb: measured in this process with a warm page cache (a cold query process "
              "on the server pays more; mmap'd pages are counted only once touched)")
        s += "\n\nG-ANN: " + ("ok" if pick["gate_ok"] else
                              "fail (advisory: no type passes; search uses the best-recall type)")
    return s


STAGE = AnnStage()


# --- compact -------------------------------------------------------------------------------------

def compact(index: str | Path, model: str, *, text_form: str = "hdr", variant: str | None = None,
            record_queries: int | None = None, log=None) -> dict:
    """Fold the delta into the vector set and bring the builds up to date (see the module notes). Under the lock."""
    import numpy as np

    from ..corpus import vindex
    from ..corpus.vecstore import ROWS_DTYPE, VecStore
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
    _READ.clear()
    try:
        rm = _load_rowmap(L, vs)
        parts = vs.parts()
        deltas = [p for p in parts if p["group"] == "deltas"]
        out = {"vector_set": vset, "rows_before": vs.rows_total(), "delta_parts": len(deltas), "folded_rows": 0,
               "dropped_rows": 0, "builds": []}
        if deltas:
            B, T = int(deltas[0]["start"]), rm.n
            tomb = vs.tombstones()
            live = np.ones(T - B, dtype=bool)
            live[tomb[(tomb >= B) & (tomb < T)] - B] = False
            live &= rm.kind[B:T] != vindex.UNKNOWN_KIND
            keep = np.nonzero(live)[0] + B
            shards = vindex.ShardSet(vs, parts)
            vecs = np.empty((keep.size, shards.dim), dtype=np.float16)
            for a in range(0, keep.size, vindex.GATHER_ROWS):  # bounded blocks
                vecs[a:a + vindex.GATHER_ROWS] = shards.gather(keep[a:a + vindex.GATHER_ROWS]).astype(np.float16)
            facts = np.zeros(keep.size, dtype=ROWS_DTYPE)
            facts["sha8"] = rm.sha8[keep]
            facts["kind"] = [rm.kinds[k].encode() for k in rm.kind[keep].tolist()]
            facts["paper"] = [(rm.papers[p] if p >= 0 else "").encode() for p in rm.paper[keep].tolist()]
            name = vs.next_part_name("extra")
            vs.write_part("extra", name, rm.ids[keep], vecs, facts, tombstones=tomb[tomb < B],
                          remove={"deltas": [p["name"] for p in deltas]})  # one meta.json write
            nfp = vindex.fingerprint(vs.parts())
            rm = rm.take(np.concatenate([np.arange(B), keep]).astype(np.int64), nfp)
            rm.save(vs.dir / "rowmap.npz")
            out.update(folded_rows=int(keep.size), dropped_rows=int((T - B) - keep.size), extra_part=name)
            log(f"folded {keep.size} delta rows into {name} ({(T - B) - keep.size} tombstoned rows dropped)")
        shards = vindex.ShardSet(vs)
        nfp = vindex.fingerprint(shards.parts)
        adir = vindex.ann_dir(L.root, vset)
        seed = int(cfg.get("seed") or DEFAULT_SEED)
        workers = int(cfg.get("workers") or 1)
        builds, types = [], []
        for mp in sorted(adir.glob("*/*/meta.json")) if adir.is_dir() else []:
            m = vindex._read_json(mp)
            t, d = m.get("type"), mp.parent
            if t not in TYPES:
                continue
            types.append(t)
            cov = m.get("coverage") or []
            built_n = int(m.get("built_n") or m.get("n") or 0)
            damaged = _intact(t, d, m)
            secs = vindex._read_json(d / "build-info.json").get("seconds")
            if damaged or nfp[:len(cov)] != cov:
                log(f"{t}/{m.get('key')}: {damaged or 'its coverage is not a prefix of the vector set any more'}: "
                    f"rebuilding")
                m, secs = _build(t, shards, d, m.get("params") or {}, seed, log, workers)
                action = "rebuilt"
            elif int(m["n"]) < shards.n and t != "binary" and shards.n >= 2 * max(1, built_n):
                log(f"{t}/{m['key']}: the set has doubled since the build ({built_n} → {shards.n}): rebuilding")
                m, secs = _build(t, shards, d, m.get("params") or {}, seed, log, workers)
                action = "rebuilt"
            elif int(m["n"]) < shards.n:
                for k in [k for k in _READ if Path(k[0]).parent == Path(d)]:
                    del _READ[k]
                m = vindex.add_rows(t, d, shards)
                action = "added"
            else:
                action = "current"
            builds.append({"type": t, "key": m["key"], "dir": d, "meta": m, "action": action, "build_seconds": secs})
        if builds:
            grid = resolve_grid(cfg)
            types = [t for t in TYPES if t in types]
            top, pick, sweep, _ = _measure_and_choose(L.root, vset, model_id, cfg, vs, rm, shards, builds, types, grid,
                                                      seed, log, record_queries)
            thr = top["thresholds"]
            again = False
            for b in builds:
                best = pick["per_type"].get(b["type"]) if pick["per_type"].get(b["type"], {}).get("key") == b["key"] \
                    else None
                ok = best is None or (best["recall_at_100"] >= thr["ann_recall_at_100"]
                                      and best["recall_at_10"] >= thr["ann_recall_at_10"])
                if not ok and b["action"] != "rebuilt" and b["type"] != "binary":
                    log(f"{b['type']}/{b['key']}: recall below the floor after adding rows: rebuilding")
                    b["meta"], b["build_seconds"] = _build(b["type"], shards, b["dir"], b["meta"].get("params") or {},
                                                           seed, log, workers)
                    b["action"] = "rebuilt"
                    again = True
            if again:
                top, pick, sweep, _ = _measure_and_choose(L.root, vset, model_id, cfg, vs, rm, shards, builds, types,
                                                          grid, seed, log, record_queries)
            for b in builds:
                mine = [r for r in sweep if r["type"] == b["type"] and r["key"] == b["key"]]
                tv = top["tuned"].get(f"{b['type']}/{b['key']}") or {}
                r = next((r for r in mine if all(r.get(k) == v for k, v in tv.items())), mine[0] if mine else None)
                out["builds"].append({"type": b["type"], "key": b["key"], "action": b["action"],
                                      "n": int(b["meta"]["n"]), "recall_at_10": r and r["recall_at_10"],
                                      "recall_at_100": r and r["recall_at_100"]})
            out.update(default=top["default"], g_ann=top["gate"]["g_ann"], rule=top["gate"]["rule"])
        man_name = f"{NAME}.{vset}"
        man = load_manifest(L, man_name)
        if man is not None:
            from .layout import write_json_atomic
            for b in builds:
                man.setdefault("shards", {})[f"{b['type']}/{b['key']}"] = {
                    "status": "done", "sha256": _build_sha(b["dir"]), "n": int(b["meta"]["n"])}
            for f, p in (("rowmap.npz", vs.dir / "rowmap.npz"), ("recall.json", adir / "recall.json"),
                         ("meta.json", adir / "meta.json")):  # rewritten by the compaction: recorded again
                if p.is_file():
                    man.setdefault("shards", {})[f] = {"status": "done", "sha256": _file_sha(p), "n": vs.rows_total()}
            write_json_atomic(L.manifest(man_name), man)
        vindex.clear_cache()
        out["rows_after"] = vs.rows_total()
        out["delta_rows_after"] = sum(int(p["n"]) for p in vs.parts() if p["group"] == "deltas")
        return out
    finally:
        lock.release()
