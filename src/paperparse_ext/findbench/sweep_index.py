"""Derived artefacts of the sweeps (PKG-20261127-186): each is built once, keyed by its parameters and the
content it is made from, and reused (a second call builds nothing).

- **Vector forms** (S-E, CPU): ``derive_vectors`` → ``vectors/<set>@<dims>[.i8]/``; ``derive_stage`` runs the same
  derivation as the ``derive`` stage (``run derive``, own manifest ``derive.<set>``; PKG-188), which ``ann`` on a
  derived set needs (S-N); (``ladder.derive_vector_set``:
  Matryoshka cut + renormalisation, per-dimension int8 stored dequantised); ``ensure_binary`` → the sign-bit
  codes ``ann/<set>/binary/sign/`` of a set (``vindex.build_first_stage``; rescored exactly in float at query
  time), rebuilt only when the set's parts changed (coverage fingerprint).
- **Lexical variants** (S-B3, CPU): ``lex_variant`` registers ``index.json: lex_variants.<name> = {tokenizer}``
  and builds ``corpus.<name>.sqlite`` through the ``lex`` stage's bulk loader (``run lex --variant NAME``, own
  manifest ``state/lex.<name>.json``). Needs the index lock free: the driver calls it between evaluations.
- **Chunk variants** (S-C): ``chunk_variant`` registers ``index.json: chunk_variants.<name>`` and runs ``run chunk
  --variant`` (CPU) → ``chunks.<name>/``; ``ensure_chunk_db`` loads those shards (bulk loader) into
  ``corpus.chunks.<name>.sqlite`` (``findbench.run.space_db`` convention, keyed by the ``chunk.<name>``
  manifest); ``chunk_vectors`` runs ``run embed --model M --variant NAME`` (an embed server) →
  ``vectors/<slug>+<name>/``.
- **First-stage grids** (S-N, CPU): ``ann_grid`` runs the ``ann`` stage's sweep instance ``ann.<set>+sn`` with the
  sweep's grid as an option (``--sweep-grid``, ``--types``; PKG-188 review E12): ``index.json: ann_grid`` and the
  plain instance ``ann.<set>`` are never touched, so a ``run ann`` done before stays current. Builds are shared under
  ``ann/<set>/<type>/<key>/`` (an intact one is reused); the sweep's table is ``ann/<set>/recall.sn.json``. When the
  sweep's grid or types differ from the instance's recorded ones, the instance is rerun with ``--redo`` (which removes
  only its table and decision file: deterministic, nothing else is rebuilt).
- **Citation expansion** (S-X): ``GraphAdapter`` maps papers ↔ works of the catalog and calls ``Graph.expand``.

``index.json`` edits only add ``lex_variants`` / ``chunk_variants`` entries (keys no stage hashes for its
default output).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

__all__ = ["derive_vectors", "derive_stage", "ensure_binary", "lex_variant", "chunk_variant", "ensure_chunk_db", "chunk_vectors",
           "ann_grid", "ann_table", "GraphAdapter", "set_config_entry", "chunk_db_path", "BuildRefused"]


class BuildRefused(RuntimeError):
    """An artefact cannot be built now (its stage refused or failed); the message names the command."""


def _cfg_path(root: Path) -> Path:
    return Path(root) / "index.json"


def set_config_entry(root: Path, key: str, name: str | None, value) -> bool:
    """Set ``index.json[key][name] = value`` (or ``index.json[key] = value`` when ``name`` is None); returns
    whether the file changed. Atomic."""
    from paperparse_ext.index.layout import read_config, write_json_atomic
    cfg = read_config(root)
    if name is None:
        if cfg.get(key) == value:
            return False
        cfg[key] = value
    else:
        cur = dict(cfg.get(key) or {})
        if cur.get(name) == value:
            return False
        cur[name] = value
        cfg[key] = cur
    write_json_atomic(_cfg_path(root), cfg)
    return True


def _run_stage(root, name, *, options=None, variant=None, redo=False):
    from paperparse_ext.index.layout import Layout
    from paperparse_ext.index.stages import run_stage
    return run_stage(Layout(root), name, options=options, variant=variant, redo=redo)


# --- vector forms ---------------------------------------------------------------------------------

def derive_vectors(root: Path, src_set: str, *, dims: int | None = None, int8: bool = False) -> str:
    from .ladder import derive_vector_set
    return derive_vector_set(root, src_set, dims=dims, int8=int8)


def derive_stage(root: Path, model_id: str, *, text_form: str = "hdr", dims: int | None = None, int8: bool = False,
                 variant: str | None = None, run_stage: Callable | None = None) -> dict:
    """``vectors/<set>@<dims>[.i8]/`` through ``run derive --model M [--text-form F] [--variant V] [--dims N] [--int8]``
    (CPU; a set ``derive_vectors`` made already is adopted without rewriting it). Nothing when its manifest passed and
    is current."""
    from paperparse_ext.index.adopted import set_name
    from paperparse_ext.index.layout import Layout, read_config
    from paperparse_ext.index.stages import StageError, stage_current
    root = Path(root)
    vset = set_name(model_id, text_form, dims, int8, variant)
    if (root / "state" / f"derive.{vset}.json").is_file():
        try:
            ok, _ = stage_current(Layout(root), read_config(root), f"derive.{vset}")
        except StageError:
            ok = False
        if ok:
            return {"built": False, "vector_set": vset}
    what = f"run derive --model {model_id}" + (f" --text-form {text_form}" if text_form != "hdr" else "") + \
        (f" --variant {variant}" if variant else "") + (f" --dims {dims}" if dims else "") + (" --int8" if int8 else "")
    try:
        code, _ = (run_stage or _run_stage)(root, "derive", options={
            "model": model_id, "text_form": None if text_form == "hdr" else text_form, "variant": variant,
            "dims": dims, "int8": bool(int8)})
    except StageError as e:
        raise BuildRefused(f"{what}: {e}") from None
    if code != 0:
        raise BuildRefused(f"{what} ended with exit {code}")
    return {"built": True, "vector_set": vset}


def ensure_binary(root: Path, vset: str, *, seed: int = 20261127, log=None) -> dict:
    """The sign-bit first stage of ``vectors/<vset>/`` under ``ann/<vset>/binary/sign/``; ``{built, key}``."""
    from paperparse_ext.corpus import vindex
    from paperparse_ext.corpus.vecstore import VecStore
    root = Path(root)
    vs = VecStore(root / "vectors" / vset)
    if not vs.meta().get("shards"):
        raise BuildRefused(f"no vector set vectors/{vset}")
    shards = vindex.ShardSet(vs)
    out = vindex.ann_dir(root, vset) / "binary" / "sign"
    meta = vindex._read_json(out / vindex.ANN_META) if (out / vindex.ANN_META).is_file() else {}
    if meta.get("coverage") == vindex.fingerprint(shards.parts) and not vindex.check_build_files(out, meta):
        return {"built": False, "key": "sign"}
    vindex.build_first_stage("binary", shards, out, seed=seed, log=log)
    return {"built": True, "key": "sign"}


# --- lexical variants -------------------------------------------------------------------------------

def lex_variant(root: Path, name: str, tokenizer: str, *, run_stage: Callable | None = None) -> dict:
    """``corpus.<name>.sqlite`` with ``tokenizer`` (``run lex --variant NAME``); nothing when its manifest
    passed and is current."""
    from paperparse_ext.index.layout import Layout, read_config
    from paperparse_ext.index.stages import StageError, stage_current
    root = Path(root)
    set_config_entry(root, "lex_variants", name, {"tokenizer": tokenizer})
    ok, _ = stage_current(Layout(root), read_config(root), f"lex.{name}") if (root / "state" /
                                                                           f"lex.{name}.json").is_file() else (False, "")
    if ok and (root / f"corpus.{name}.sqlite").is_file():
        return {"built": False, "db": f"corpus.{name}.sqlite"}
    try:
        code, _ = (run_stage or _run_stage)(root, "lex", variant=name)
    except StageError as e:
        raise BuildRefused(f"run lex --variant {name}: {e}") from None
    if code not in (0,):
        raise BuildRefused(f"run lex --variant {name} ended with exit {code}")
    return {"built": True, "db": f"corpus.{name}.sqlite"}


# --- chunk variants ---------------------------------------------------------------------------------

def chunk_db_path(root: Path, name: str) -> Path:
    from .run import space_db
    return space_db(root, f"chunk:{name}")


def chunk_variant(root: Path, name: str, max_tokens: int, overlap: float, *,
                  run_stage: Callable | None = None) -> dict:
    """``chunks.<name>/`` through ``run chunk --variant NAME`` (CPU)."""
    from paperparse_ext.index.layout import Layout, read_config
    from paperparse_ext.index.stages import StageError, stage_current
    root = Path(root)
    set_config_entry(root, "chunk_variants", name, {"max_tokens": int(max_tokens), "overlap": float(overlap)})
    if (root / "state" / f"chunk.{name}.json").is_file():
        ok, _ = stage_current(Layout(root), read_config(root), f"chunk.{name}")
        if ok:
            return {"built": False, "dir": f"chunks.{name}"}
    try:
        code, _ = (run_stage or _run_stage)(root, "chunk", variant=name)
    except StageError as e:
        raise BuildRefused(f"run chunk --variant {name}: {e}") from None
    if code != 0:
        raise BuildRefused(f"run chunk --variant {name} ended with exit {code}")
    return {"built": True, "dir": f"chunks.{name}"}


def _chunk_key(root: Path, name: str) -> dict | None:
    p = Path(root) / "state" / f"chunk.{name}.json"
    if not p.is_file():
        return None
    m = json.loads(p.read_text(encoding="utf-8"))
    if m.get("status") != "done":
        return None
    return {"variant": name, "shards": {k: (v or {}).get("sha256") for k, v in sorted((m.get("shards") or {}).items())}}


def ensure_chunk_db(root: Path, name: str, *, log=None) -> dict:
    """``corpus.chunks.<name>.sqlite`` from ``chunks.<name>/`` (``stage_lex.load_shards`` / ``load_cites``),
    keyed by the ``chunk.<name>`` manifest's shard hashes (``<db>.key.json``); a current file is kept."""
    import re

    from paperparse_ext.corpus.db import SqliteStore
    from paperparse_ext.index.layout import write_json_atomic
    from paperparse_ext.index.stage_lex import load_cites, load_shards
    root = Path(root)
    key = _chunk_key(root, name)
    if key is None:
        raise BuildRefused(f"chunks.{name}/ is not built (run chunk --variant {name})")
    db = chunk_db_path(root, name)
    kp = db.with_name(db.name + ".key.json")
    if db.is_file() and kp.is_file() and json.loads(kp.read_text(encoding="utf-8")) == key:
        return {"built": False, "db": db.name}
    d = root / f"chunks.{name}"
    shards = sorted(p for p in d.glob("shard-*.jsonl.gz") if re.fullmatch(r"shard-\d+\.jsonl\.gz", p.name))
    tmp = db.with_name(db.name + ".tmp")
    for p in (tmp, tmp.with_name(tmp.name + "-journal")):
        if p.exists():
            p.unlink()
    say = log or (lambda m: None)
    store = SqliteStore(tmp)
    try:
        ld = load_shards(store, shards, None, say)
        cites = sorted(p for p in d.glob("cite-shard-*.jsonl.gz"))
        if cites:
            load_cites(store, cites, ld["papers"], say)
        if hasattr(store, "finish_bulk"):
            store.finish_bulk()
    finally:
        store.close()
    tmp.replace(db)
    write_json_atomic(kp, key)
    return {"built": True, "db": db.name}


def chunk_vectors(root: Path, model_id: str, name: str | None, *, endpoints=None, text_form: str = "hdr",
                  run_stage: Callable | None = None) -> dict:
    """``vectors/<slug>[~form][+<name>]/`` through ``run embed --model M [--text-form F] [--variant NAME]`` (needs
    the model's local server; a local arm only)."""
    from paperparse_ext.index.stage_embed import vector_dir_name
    from paperparse_ext.index.stages import StageError
    vdir = Path(root) / "vectors" / vector_dir_name(model_id, text_form, name)
    what = f"run embed --model {model_id}" + (f" --text-form {text_form}" if text_form != "hdr" else "") + \
        (f" --variant {name}" if name else "")
    try:
        code, _ = (run_stage or _run_stage)(root, "embed", options={
            "model": model_id, "variant": name, "endpoint": endpoints,
            "text_form": None if text_form == "hdr" else text_form})
    except StageError as e:
        raise BuildRefused(f"{what}: {e}") from None
    if code != 0:
        raise BuildRefused(f"{what} ended with exit {code}")
    return {"built": True, "dir": vdir.name}


# --- first-stage grids ------------------------------------------------------------------------------

def ann_grid(root: Path, model_id: str, grid: dict, *, types=None, text_form: str = "hdr", variant: str | None = None,
             dims: int | None = None, int8: bool = False, run_stage: Callable | None = None) -> dict:
    """Run the ``ann`` sweep instance ``ann.<set>+sn`` of ``model_id`` with ``grid`` (``--sweep-grid``, ``--types``;
    a derived set: ``--dims`` / ``--int8``); returns ``{rows, vector_set}`` (``ann/<set>/recall.sn.json``)."""
    from paperparse_ext.index.adopted import set_name
    from paperparse_ext.index.stages import StageError
    root = Path(root)
    vset = set_name(model_id, text_form, dims or None, bool(int8), variant)
    opts = {"model": model_id, "types": ",".join(types) if types else None,
            "text_form": None if text_form == "hdr" else text_form, "variant": variant,
            "sweep_grid": json.loads(json.dumps(grid, sort_keys=True))}
    if dims or int8:  # a derived set (S-N on the adopted vector form; PKG-188)
        opts.update(dims=dims or None, int8=bool(int8))
    man_p = root / "state" / f"ann.{vset}+sn.json"
    redo = False
    if man_p.is_file():  # another grid or types than the instance ran with: rerun it (its own files only)
        inst = (json.loads(man_p.read_text(encoding="utf-8")).get("instance") or {})
        redo = inst.get("sweep_grid") != opts["sweep_grid"] or (inst.get("types") or None) != opts["types"]
    try:
        code, _ = (run_stage or _run_stage)(root, "ann", options=opts, redo=redo) if redo else \
            (run_stage or _run_stage)(root, "ann", options=opts)
    except StageError as e:
        raise BuildRefused(f"run ann --model {model_id}: {e}") from None
    if code not in (0,):
        raise BuildRefused(f"run ann --model {model_id} ended with exit {code}")
    return {"vector_set": vset, "rows": ann_table(root, vset)}


SWEEP_TABLE = "recall.sn.json"


def ann_table(root: Path, vset: str) -> list[dict]:
    """The sweep instance's recall table of ``vectors/<vset>`` (``ann/<vset>/recall.sn.json``)."""
    p = Path(root) / "ann" / vset / SWEEP_TABLE
    if not p.is_file():
        return []
    return list(json.loads(p.read_text(encoding="utf-8")).get("rows") or [])


# --- citation expansion -----------------------------------------------------------------------------

class GraphAdapter:
    """Papers ↔ works of the index's catalog; ``expand(papers, **knobs)`` → in-corpus paper ids in score
    order (``refs.graph.Graph.expand``)."""

    def __init__(self, root: Path):
        from paperparse_ext.lit.config import catalog_path
        from paperparse_ext.refs import graph as G
        from paperparse_ext.refs.tools import open_readonly
        path = catalog_path(root)
        if not Path(path).is_file():
            raise BuildRefused(f"no catalog in {root} (run refs)")
        self.cat = open_readonly(path)
        self.g = G.load(self.cat)
        self.papers = G.corpus_papers(self.cat)       # work -> [paper ids]
        self.work_of = {p: w for w, ps in self.papers.items() for p in ps}

    def expand(self, seeds: list[str], *, hops: int = 1, per_seed: int = 50, damping: float = 1.0,
               hub_percentile: float = 99.9, k: int = 100) -> list[str]:
        works = list(dict.fromkeys(self.work_of[p] for p in seeds if p in self.work_of))
        if not works:
            return []
        out = []
        for r in self.g.expand(works, hops=hops, per_seed=per_seed, damping=damping, hub_percentile=hub_percentile,
                               k=k):
            out += self.papers.get(r["work_id"]) or []
        return list(dict.fromkeys(out))

    def close(self):
        try:
            self.cat.close()
        except Exception:  # noqa: BLE001 - closing a read-only handle
            pass
