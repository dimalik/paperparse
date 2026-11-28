"""S8b ``derive``: the adopted vector form of an embedded set (PKG-20261128-188, ruling R3) — CPU, after ``embed``.

``run derive --adopted`` (model, text form, width and int8 from ``index.json: sweeps_adopted``, ``index.adopted``)
or ``run derive --model ID [--text-form FORM] [--variant NAME] [--dims N] [--int8]`` writes
``vectors/<set>@<dims>[.i8]/`` from ``vectors/<set>/`` (``findbench.sweep_index.derive_vectors`` →
``findbench.ladder.derive_vector_set``: the Matryoshka cut renormalised; int8 = per-dimension symmetric scales fitted
on a seeded sample, stored dequantised as float16 and renormalised). One run per derived set (``INSTANCES``): the
instance ``derive.<derived set>`` with its own manifest, report and log. A width equal to the model's native width,
``native`` or none and float16 is nothing to derive: ``run`` exits 2 with ``error.code`` ``nothing_to_do`` (the plan
then lists ``skip derive``). ``precision: binary`` derives nothing either (the sign-bit first stage of ``ann`` on the
float vectors; R4).

Kept apart from ``embed`` so that a changed vector form never forces a GPU re-embed (C-173): the embed instances'
inputs are unchanged. The derivation is idempotent on ``derived_from`` (the source's shard hashes and the
parameters): a set the sweeps derived already is adopted without rewriting a shard. Not resumable inside: a restart
begins again (the result is the same bytes). ``--redo`` removes only the files derive owns — the shard files, its
``meta.json`` and ``int8-scales.npy`` — never the directory: the ``rowmap.npz`` that ``ann`` writes there stays (it is
a recorded shard of the ``ann`` instance; review ruling).

Recorded shards: every vector shard (``_pair_sha`` of its vector and id files), ``int8-scales.npy`` (an int8 set: the
scales the vectors were quantised with) and ``meta.json`` (ruling: recorded — it is written once by the derivation,
holds no wall-clock value and is never rewritten while ``derived_from`` matches; ``ann``'s row map and ``compact``
do not touch it), so ``verify`` hashes every file derive writes.

Input hash: the source ``embed.<set>`` shards and ``{source, dims, int8, sample, seed}``. Code hash: this module plus
``VECTORS_FORMAT`` and ``DERIVE_FORMAT`` (the computation of ``ladder.derive_vector_set``). Checks (all blocking):
per shard the id list equals the source shard's (lists, not counts; C-172), the width equals the adopted width (the
native width for int8 only), the row counts are equal, and every row norm of a seeded sample (≤ ``DUP_SAMPLE`` rows)
is within ``NORM_TOL`` of 1. NumPy and the vector store are imported inside functions.
"""

from __future__ import annotations

import copy
import re

from .stages import EXIT_USAGE, Check, Context, Stage, StageError, StageResult, load_manifest

__all__ = ["STAGE", "INT8_SAMPLE", "INT8_SEED", "resolve"]

NAME = "derive"
ORDER = 85
NEEDS = ["embed"]
INSTANCES = True

# the sample and seed of ``findbench.ladder.derive_vector_set`` (that module imports NumPy; a test keeps them equal)
INT8_SAMPLE = 100_000
INT8_SEED = 20261127
NOTHING = "nothing to derive: the adopted vector form is the native float16 set"
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


def _usage(msg: str) -> StageError:
    return StageError("usage", msg, EXIT_USAGE)


def _int(v, what: str) -> int | None:
    if v is None:
        return None
    try:
        n = int(v)
    except (TypeError, ValueError):
        raise _usage(f"{what} must be a positive integer, not {v!r}")
    if isinstance(v, bool) or n <= 0:
        raise _usage(f"{what} must be a positive integer, not {v!r}")
    return n


def resolve(options: dict, cfg: dict) -> dict:
    """``{model, text_form, variant, dims, int8}`` of a derive / ann request: ``--adopted`` resolves them from
    ``index.json`` (a given option that disagrees is exit 2); a width equal to the native one is None."""
    from ..corpus import models
    from . import adopted as A
    from .stage_embed import EmbedStage
    dims = _int(options.get("dims"), "--dims")
    int8 = bool(options.get("int8"))
    if options.get("adopted"):
        try:
            s = A.build_settings(cfg)
        except ValueError as e:
            raise _usage(f"index.json {e}")
        if not s["embedder"]:
            raise _usage("--adopted: index.json names no embedder (sweeps_adopted.values.embedder or embedders)")
        want = {"model": s["embedder"], "text_form": s["text_form"], "dims": s["dims"], "int8": s["int8"]}
        given = {}
        if options.get("model"):
            given["model"] = EmbedStage._spec(options["model"]).model_id
        if options.get("text_form"):
            given["text_form"] = options["text_form"]
        if dims is not None:
            nat = models.spec(want["model"]).native_dim
            given["dims"] = None if nat and dims == nat else dims
        if int8:
            given["int8"] = True
        bad = {k: (v, want[k]) for k, v in given.items() if v != want[k]}
        if options.get("variant"):
            bad["variant"] = (options["variant"], None)
        if bad:
            raise _usage("--adopted disagrees with " + "; ".join(f"--{k.replace('_', '-')} {v[0]!r} (index.json: "
                                                                  f"{v[1]!r})" for k, v in bad.items()))
        return {**want, "variant": None}
    if not options.get("model"):
        raise _usage("derive needs --model ID or --adopted")
    model = EmbedStage._spec(options["model"]).model_id
    form = options.get("text_form") or "hdr"
    if not _NAME_RE.match(form):
        raise _usage(f"bad text form {form!r}")
    var = options.get("variant") or None
    if var == "sn":  # reserved: ann.<set>+sn is the S-N sweep instance
        raise _usage("the variant name 'sn' is reserved (the ann sweep instance)")
    if var is not None and not _NAME_RE.match(var):
        raise _usage(f"bad variant name {var!r}")
    nat = models.spec(model).native_dim
    if dims is not None and nat and dims > nat:
        raise _usage(f"--dims {dims} is above the native width {nat} of {model}")
    if dims is not None and nat and dims == nat:
        dims = None
    return {"model": model, "text_form": form, "variant": var, "dims": dims, "int8": int8}


class DeriveStage(Stage):
    name = NAME
    order = ORDER
    needs = NEEDS
    formats = ("VECTORS_FORMAT", "DERIVE_FORMAT")
    options = ("model", "text_form", "variant", "dims", "int8", "adopted")

    model_id: str | None = None
    text_form = "hdr"
    variant: str | None = None
    dims: int | None = None
    int8 = False
    src_set = ""
    vecdir = ""

    def validate_options(self, options: dict, cfg: dict) -> None:
        r = resolve(options, cfg)
        if not (r["dims"] or r["int8"]):
            raise StageError("nothing_to_do", NOTHING, EXIT_USAGE)

    def instance(self, options: dict, cfg: dict) -> "DeriveStage":
        from .adopted import set_name
        r = resolve(options, cfg)
        if not (r["dims"] or r["int8"]):
            raise StageError("nothing_to_do", NOTHING, EXIT_USAGE)
        st = copy.copy(self)
        st.model_id, st.text_form, st.variant = r["model"], r["text_form"], r["variant"]
        st.dims, st.int8 = r["dims"], bool(r["int8"])
        st.src_set = set_name(st.model_id, st.text_form, variant=st.variant)
        st.vecdir = set_name(st.model_id, st.text_form, st.dims, st.int8, st.variant)
        st.name = f"{NAME}.{st.vecdir}"
        st.variant_of = NAME
        st.instance_options = {"model": st.model_id, "text_form": st.text_form, "dims": st.dims, "int8": st.int8}
        if st.variant:
            st.instance_options["variant"] = st.variant
        return st

    def required_instances(self, cfg: dict) -> list[str]:
        from . import adopted as A
        try:
            return [f"{NAME}.{A.vector_set(cfg)}"] if A.derived(cfg) else []
        except ValueError:
            return []

    def gate_role(self, cfg: dict) -> str:
        return "required" if self.required_instances(cfg) else "optional"

    @property
    def embed_instance(self) -> str:
        return f"embed.{self.src_set}"

    def inputs(self, ctx: Context) -> dict:
        man = load_manifest(ctx.layout, self.embed_instance) or {}
        ins = {"config": {}, "needs": {self.embed_instance: {k: {"sha256": v.get("sha256"), "n": v.get("n")}
                                                             for k, v in sorted((man.get("shards") or {}).items())}}}
        if self.model_id:
            ins["instance"] = {"source": self.src_set, "dims": self.dims, "int8": self.int8,
                               "sample": INT8_SAMPLE, "seed": INT8_SEED}
        return ins

    OWN_FILES = ("meta.json", "int8-scales.npy")

    def outputs(self, ctx):
        """The files derive writes (never the directory: ``ann``'s ``rowmap.npz`` lives there too)."""
        if not self.model_id:
            return []
        d = ctx.layout.vectors / self.vecdir
        out = [d / f for f in self.OWN_FILES]
        for p in sorted(d.glob("*.npy")) if d.is_dir() else []:
            if p.name.startswith("shard-"):  # shard-NNNN.{f16,ids}.npy (and their rows files)
                out.append(p)
        return out

    def shard_sha256(self, ctx, name):
        from ..corpus.vecstore import VecStore
        from .stage_embed import _pair_sha
        from .stages import file_sha256
        if name in self.OWN_FILES:
            p = ctx.layout.vectors / self.vecdir / name
            return file_sha256(p) if p.is_file() else None
        vs = VecStore(ctx.layout.vectors / self.vecdir)
        if vs.shard(name) is None:
            return None
        return _pair_sha(file_sha256(vs.vec_path(name)), file_sha256(vs.ids_path(name)))

    def preflight(self, layout, cfg: dict, options: dict) -> None:
        from .stages import manifest_passes, stage_current
        if not manifest_passes(load_manifest(layout, self.embed_instance)):
            raise StageError("needs", f"{self.embed_instance} has not passed; run embed --model {self.model_id}"
                                      + (f" --text-form {self.text_form}" if self.text_form != "hdr" else "")
                                      + " first", EXIT_USAGE, missing=[self.embed_instance])
        ok, why = stage_current(layout, cfg, self.embed_instance)
        if not ok:
            raise StageError("stale", why, EXIT_USAGE, stale=self.embed_instance)

    def run(self, ctx: Context) -> StageResult:
        from ..corpus.vecstore import VecStore
        from ..findbench import ladder
        from ..findbench.sweep_index import derive_vectors
        if (ladder.INT8_SAMPLE, ladder.INT8_SEED) != (INT8_SAMPLE, INT8_SEED):  # pragma: no cover - kept equal by a test
            raise StageError("stage_failed", "derive: INT8_SAMPLE / INT8_SEED differ from findbench.ladder")
        L = ctx.layout
        src = VecStore(L.vectors / self.src_set)
        sm = src.meta()
        if not sm.get("shards"):
            raise StageError("needs", f"no vector shards in vectors/{self.src_set}", EXIT_USAGE)
        dst_dir = L.vectors / self.vecdir
        before = {p.name: p.stat().st_mtime_ns for p in dst_dir.iterdir()} if dst_dir.is_dir() else {}
        ctx.set_shards_total(len(sm["shards"]) + 1 + int(self.int8))  # + meta.json (+ int8-scales.npy)
        ctx.log(f"{self.src_set} -> {self.vecdir} (dims {self.dims or 'native'}, int8 {self.int8})")
        name = derive_vectors(L.root, self.src_set, dims=self.dims, int8=self.int8)
        if name != self.vecdir:  # pragma: no cover - one naming rule
            raise StageError("stage_failed", f"derive wrote vectors/{name}, expected vectors/{self.vecdir}")
        dst = VecStore(dst_dir)
        rewritten = sorted(n for n, t in before.items() if (dst_dir / n).is_file() and
                           (dst_dir / n).stat().st_mtime_ns != t)
        adopted = bool(before) and not rewritten
        for s in sorted(dst.meta().get("shards") or [], key=lambda s: s["name"]):
            ctx.record_shard(s["name"], self.shard_sha256(ctx, s["name"]), int(s["n"]))
        for f in self.OWN_FILES:  # the scales of an int8 set and the set's meta.json (module notes)
            sha = self.shard_sha256(ctx, f)
            if sha is not None:
                ctx.record_shard(f, sha, int(dst.meta().get("n") or 0))
        dm = dst.meta()
        ctx.log(f"{len(dm.get('shards') or [])} shards, {dm.get('n')} rows, dim {dm.get('dim')}"
                + (" (existing set adopted, nothing rewritten)" if adopted else ""))
        return StageResult(numbers={"source": self.src_set, "vector_set": self.vecdir, "rows": dm.get("n"),
                                    "dim": dm.get("dim"), "source_rows": sm.get("n"), "source_dim": sm.get("dim"),
                                    "shards": len(dm.get("shards") or []), "adopted_existing": adopted},
                           summary=f"vectors/{self.vecdir} from vectors/{self.src_set}: {dm.get('n')} rows, dim "
                                   f"{dm.get('dim')}" + ("; an existing set was adopted (no shard rewritten)"
                                                          if adopted else ""),
                           params={"model": self.model_id, "text_form": self.text_form, "variant": self.variant,
                                   "dims": self.dims, "int8": self.int8, "sample": INT8_SAMPLE if self.int8 else None,
                                   "seed": INT8_SEED if self.int8 else None, "note": dm.get("derived_note")})

    def checks(self, ctx: Context) -> list[Check]:
        import numpy as np

        from ..corpus.vecstore import VecStore
        from .stage_embed import CHECK_BLOCK_ROWS, DUP_SAMPLE, NORM_TOL
        L = ctx.layout
        src, dst = VecStore(L.vectors / self.src_set), VecStore(L.vectors / self.vecdir)
        sm, dm = src.meta(), dst.meta()
        sshards = {s["name"]: s for s in sm.get("shards") or []}
        dshards = {s["name"]: s for s in dm.get("shards") or []}
        native = int(sm.get("dim") or 0)
        want_dim = self.dims or native
        id_bad = rows_bad = 0
        names = sorted(set(sshards) | set(dshards))
        for n in names:
            if n not in sshards or n not in dshards:
                id_bad += 1
                continue
            sids, _ = src.open_shard(n)
            dids, dv = dst.open_shard(n)
            if [bytes(x) for x in sids.tolist()] != [bytes(x) for x in dids.tolist()]:  # lists, not counts
                id_bad += 1
            rows_bad += int(dv.shape[0] != int(sshards[n]["n"]) or dv.shape[0] != len(dids))
        dim_bad = int(int(dm.get("dim") or 0) != want_dim)
        total = int(dm.get("n") or 0)
        rng = np.random.default_rng(int(ctx.cfg.get("seed") or INT8_SEED))
        pick = np.sort(rng.choice(total, size=min(DUP_SAMPLE, total), replace=False)) if total else np.zeros(0, int)
        max_dev, start = 0.0, 0
        for n in sorted(dshards):
            cnt = int(dshards[n]["n"])
            sel = pick[(pick >= start) & (pick < start + cnt)] - start
            if sel.size:
                _, m = dst.open_shard(n)
                for a in range(0, sel.size, CHECK_BLOCK_ROWS):
                    blk = np.asarray(m[sel[a:a + CHECK_BLOCK_ROWS]], dtype=np.float32)
                    max_dev = max(max_dev, float(np.max(np.abs(np.linalg.norm(blk, axis=1) - 1.0))))
            start += cnt
        nums = ctx.result.numbers
        nums.update(shards_id_mismatch=id_bad, shards_rows_mismatch=rows_bad, dim=int(dm.get("dim") or 0),
                    want_dim=want_dim, norm_sample=int(pick.size), max_norm_deviation=round(max_dev, 6))
        return [Check("shards_id_mismatch", id_bad, 0, "=="),
                Check("shards_rows_mismatch", rows_bad + int(total != int(sm.get("n") or 0)), 0, "=="),
                Check("width_mismatch", dim_bad, 0, "=="),
                Check("max_norm_deviation", round(max_dev, 6), NORM_TOL, "<=")]


STAGE = DeriveStage()
