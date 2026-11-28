"""Releases of an index directory (design [D85] §8; PKG-20261127-184): tiers, ``release.json``, text tars, verify.

A release is the index directory as built, described by ``release.json`` (schema ``paperparse-release/1``):
every file once, with its bytes, sha256 and **tier**; the release's defaults for query time; the gates measured
on it. It is immutable: a later change to a listed file is reported by ``verify``; ``defaults set`` edits only
``defaults`` (the hash keeps covering the released defaults, kept under ``defaults_released``).

Tiers (by path, ``tier_of``):

- ``T1`` paper-level data: ``catalog.sqlite``, ``meta/**``, ``cards/**``, ``enrich.sqlite``, ``bench/regress/**``,
  ``bench/sets/manifest.json``, ``index.json``, plus what the laptop's tools read beside them: ``state/**`` (the
  stage manifests: ``regress`` and the dense index's currency read them), ``inventory.jsonl``, ``ids.txt``;
- ``T2`` ``corpus.sqlite`` (and lexical variants ``corpus.<name>.sqlite``);
- ``T3`` ``vectors/<set>/**`` and ``ann/<set>/**`` — one sub-tier per vector set (``slug``), so ``rowmap.npz`` and
  ``ann/<set>/meta.json`` travel with their set;
- ``T4`` text: ``text/shard-NNNN.tar`` (built here from ``papers/<id>/{paper.json,paper.md,manifest.json}``,
  ``TAR_PAPERS`` papers each, sorted names, zeroed mtimes, links dereferenced), ``enrich/shard-NNNN.tar`` (the
  per-paper record directories ``enrich/<id>/``) and the other files under ``enrich/``, ``refs/**``,
  ``chunks/**`` / ``chunks.<NAME>/**`` (needed on a sample for the hosted comparison arms and re-embedding);
- ``T5`` figures: one entry per paper shard (``figures/shard-NNNN``, ``kind: tree``) whose sha256 is a tree hash
  over the shard's ``papers/<id>/figures/**`` files;
- ``R0`` ``reports/**``, ``logs/**``; ``B`` the rest of ``bench/**`` (never ``bench/sets/cache/`` or
  ``bench/regress/last/``); ``X`` anything else (listed, never pulled by default, warned in the stage report).

Not listed: ``release.json`` itself and the release stage's own manifest, log and report, ``pulled.json``, ``release-files-*.txt``, ``reports-*.tar.gz``, ``papers/**``
(text tars and figure trees stand for it), ``run/``, ``sessions/``, hidden names (temporary files, set-aside
profiles), SQLite ``-shm`` files.

``release_sha256`` is the sha256 of the canonical ``release.json`` with only the entries that are neither mutable
nor R0 (``hashed``: reports and logs carry wall-clock values; a change there is a ``verify`` note), without
``counts`` / ``tiers`` and without ``created`` (the only wall-clock value of the file),
``gates`` (measurements about the release, made on each machine), ``release``, ``release_sha256`` and the edit
bookkeeping of ``defaults set``; with ``defaults_released`` (when present) standing for ``defaults``.
A sample release's default pull set is T1–T4 with every vector set; a full release has none (it stays on the server).
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import re
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .layout import dumps_line, read_config, write_json_atomic, write_text_atomic

__all__ = ["RELEASE_SCHEMA", "RELEASE_FILE", "PULLED_FILE", "TAR_PAPERS", "TIERS", "DEFAULT_SAMPLE_TIERS",
           "tier_of", "tier_key", "build_text_tars", "build_enrich_tars", "list_files", "figure_trees",
           "release_defaults", "sweeps_status", "build_release", "release_sha256", "verify", "load_release",
           "set_default", "link_sample", "default_pull_set", "stray_versions", "file_list_text", "tree_sha256",
           "tar_bytes", "safe_rel", "safe_paper_id", "unsafe_entry", "hashed", "FIELDS", "MUTABLE_PREFIXES", "SAMPLE_STATS_NOTE", "FULL_STAYS", "record_gate", "write_release",
           "sweeps_record", "default_vector_set"]

RELEASE_SCHEMA = "paperparse-release/1"
RELEASE_FILE = "release.json"
PULLED_FILE = "pulled.json"
TAR_PAPERS = 1000
TEXT_DIR = "text"
ENRICH_DIR = "enrich"
TEXT_MEMBERS = ("paper.json", "paper.md", "manifest.json")
TIERS = ("T1", "T2", "T3", "T4", "T5", "R0", "B", "X")
DEFAULT_SAMPLE_TIERS = ("T1", "T2", "T3", "T4")
# Files the laptop's own tools rewrite on its copy (``regress --update``: the baseline and the bench manifest):
# a change there is reported by ``verify`` as a note, never as a damaged release.
MUTABLE_PREFIXES = ("state/", "bench/regress/baseline.json")
SAMPLE_STATS_NOTE = ("a sample release: its term statistics (BM25 document frequencies) and citation rates "
                     "(in-corpus links) are those of the sample's papers, not of the full corpus; absolute gates "
                     "are read on the full build")
FULL_STAYS = "the full release is meant to stay on the server"
_EXCLUDED_TOP = {"papers", "run", "sessions"}
_T1_FILES = {"catalog.sqlite", "enrich.sqlite", "index.json", "inventory.jsonl", "ids.txt", "bench/sets/manifest.json"}
_T1_DIRS = {"meta", "cards", "state"}
# the release stage's own manifest, log and report: written while and after the files are hashed
_OWN_FILES = {"state/release.json", "logs/release.log", "reports/release.json", "reports/release.md"}
_HASH_EXCLUDE = ("created", "gates", "release", "release_sha256", "defaults_edited_at", "defaults_released",
                 "defaults_edits")
_FS_MAP = {"exact": "flat"}  # ladder first-stage names → vindex names


# --- tiers ----------------------------------------------------------------------------------------

def tier_of(rel: str, paper_ids: set | frozenset = frozenset()) -> tuple[str, str | None] | None:
    """``(tier, vector set or None)`` of a path relative to the index directory; None = not part of the release."""
    parts = rel.split("/")
    if any(p.startswith(".") for p in parts) or rel in (RELEASE_FILE, PULLED_FILE):
        return None
    top = parts[0]
    if len(parts) == 1 and (re.fullmatch(r"release-files-.*\.txt", rel) or re.fullmatch(r"reports-.*\.tar\.gz", rel)):
        return None
    if top in _EXCLUDED_TOP or rel.endswith("-shm") or rel in _OWN_FILES:
        return None
    if rel.startswith("bench/sets/cache/") or rel.startswith("bench/regress/last/"):
        return None
    if top == ENRICH_DIR and len(parts) >= 3 and parts[1] in paper_ids:
        return None  # packed into enrich/shard-NNNN.tar
    base = rel[:-len("-wal")] if rel.endswith("-wal") else rel
    if base in _T1_FILES or (top in _T1_DIRS and len(parts) > 1) or base.startswith("bench/regress/"):
        return "T1", None
    if len(parts) == 1 and re.fullmatch(r"corpus(\.[A-Za-z0-9_=+~@-]+)?\.sqlite", base):
        return "T2", None
    if top in ("vectors", "ann") and len(parts) >= 3:
        return "T3", parts[1]
    if top in (TEXT_DIR, ENRICH_DIR, "refs") or top == "chunks" or top.startswith("chunks."):
        return ("T4", None) if len(parts) > 1 else ("X", None)
    if top in ("reports", "logs") and len(parts) > 1:
        return "R0", None
    if top == "bench" and len(parts) > 1:
        return "B", None
    return "X", None


_CTRL = re.compile(r"[\x00-\x1f\x7f]")
_PID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def safe_rel(path) -> bool:
    """A manifest path is used only when it is relative, has no ``..`` / empty / ``.`` part, does not start with
    ``/`` or ``-`` and holds no control character (PKG-184 review: a release.json is untrusted input)."""
    if not isinstance(path, str) or not path or path.startswith(("/", "-")) or _CTRL.search(path) or "\\" in path:
        return False
    return all(p not in ("", ".", "..") for p in path.split("/"))


def safe_paper_id(pid) -> bool:
    return isinstance(pid, str) and bool(_PID_RE.match(pid))


def unsafe_entry(e) -> str | None:
    """Why a ``release.json: files`` entry must not be used (None: it may)."""
    if not isinstance(e, dict) or not safe_rel(e.get("path")):
        return f"unsafe path {str((e or {}).get('path') if isinstance(e, dict) else e)[:80]!r}"
    if not isinstance(e.get("bytes"), int) or e["bytes"] < 0 or not re.fullmatch(r"[0-9a-f]{64}", str(e.get("sha256"))):
        return "unsafe entry (bytes / sha256)"
    if e.get("kind") == "tree":
        if not re.fullmatch(r"figures/shard-[0-9]{4,}", e["path"]):
            return f"reserved path {e['path'][:80]!r} for a figure tree"
        if not all(safe_paper_id(p) for p in e.get("papers") or []):
            return "unsafe paper id in a figure tree"
        return None
    # reserved names: release.json, pulled.json, papers/**, run/, sessions/, hidden files, ... (what no release lists)
    t = tier_of(e["path"])
    if t is None:
        return f"reserved path {e['path'][:80]!r}"
    if e.get("tier") != t[0] or (t[0] == "T3" and e.get("slug") != t[1]):
        return f"tier {e.get('tier')!r} does not match the path {e['path'][:80]!r}"
    return None


def tier_key(entry: dict) -> str:
    """``T3:<set>`` for a vector set's files, else the tier."""
    if not isinstance(entry, dict):
        return "?"
    return f"T3:{entry['slug']}" if entry.get("tier") == "T3" and entry.get("slug") else str(entry.get("tier"))


# --- deterministic tars -----------------------------------------------------------------------------

def _tar_info(name: str, size: int) -> tarfile.TarInfo:
    ti = tarfile.TarInfo(name)
    ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = size, 0, 0o644, 0, 0, "", ""
    ti.type = tarfile.REGTYPE
    return ti


def tar_bytes(members: list[tuple[str, Path]]) -> tuple[bytes, int]:
    """A tar of ``(name in the tar, file)`` (sorted by name; links followed; mtime 0, mode 0644, owner 0) and the
    sum of the members' sizes. Byte-identical for identical inputs."""
    buf = io.BytesIO()
    unpacked = 0
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name, path in sorted(members):
            data = Path(path).read_bytes()
            unpacked += len(data)
            tar.addfile(_tar_info(name, len(data)), io.BytesIO(data))
    return buf.getvalue(), unpacked


def _tar_job(job: tuple[str, str, list[tuple[str, str]]]) -> dict:
    root, rel, members = job
    data, unpacked = tar_bytes([(n, Path(p)) for n, p in members])
    out = Path(root) / rel
    old = out.read_bytes() if out.is_file() else None
    if old != data:
        from .layout import write_bytes_atomic
        write_bytes_atomic(out, data)
    return {"path": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "papers": len(
        {n.split("/")[1] for n, _ in members}), "members": len(members), "unpacked_bytes": unpacked}


def _shards(ids: list[str], size: int) -> list[list[str]]:
    return [ids[i:i + size] for i in range(0, len(ids), size)]


def _run_jobs(jobs: list, workers: int) -> list[dict]:
    from .stages import parallel
    return [r for _, r in parallel(_tar_job, jobs, workers)]


def build_text_tars(root: Path, paper_ids: list[str], *, workers: int = 1, size: int = TAR_PAPERS) -> list[dict]:
    """``text/shard-NNNN.tar`` of ``papers/<id>/{paper.json,paper.md,manifest.json}`` per ``size`` papers (sorted);
    stale shards beyond the new count are removed. Returns one entry per tar (path, bytes, sha256, unpacked_bytes)."""
    root = Path(root)
    jobs = []
    for i, ids in enumerate(_shards(sorted(paper_ids), size)):
        members = [(f"papers/{pid}/{m}", str(root / "papers" / pid / m)) for pid in ids for m in TEXT_MEMBERS
                   if (root / "papers" / pid / m).exists()]
        jobs.append((str(root), f"{TEXT_DIR}/shard-{i:04d}.tar", members))
    keep = {j[1] for j in jobs}
    for p in sorted((root / TEXT_DIR).glob("shard-*.tar")) if (root / TEXT_DIR).is_dir() else []:
        if f"{TEXT_DIR}/{p.name}" not in keep:
            p.unlink()
    return sorted(_run_jobs(jobs, workers), key=lambda r: r["path"])


def build_enrich_tars(root: Path, paper_ids: list[str], *, workers: int = 1, size: int = TAR_PAPERS) -> list[dict]:
    """``enrich/shard-NNNN.tar`` of the per-paper record directories ``enrich/<id>/**`` (papers that have one)."""
    root = Path(root)
    edir = root / ENRICH_DIR
    have = sorted(p for p in paper_ids if (edir / p).is_dir()) if edir.is_dir() else []
    jobs = []
    for i, ids in enumerate(_shards(have, size)):
        members = []
        for pid in ids:
            for f in sorted((edir / pid).rglob("*")):
                rel = f.relative_to(root).as_posix()
                if f.is_file() and not any(x.startswith(".") for x in rel.split("/")):
                    members.append((rel, str(f)))
        jobs.append((str(root), f"{ENRICH_DIR}/shard-{i:04d}.tar", members))
    keep = {j[1] for j in jobs}
    for p in sorted(edir.glob("shard-*.tar")) if edir.is_dir() else []:
        if f"{ENRICH_DIR}/{p.name}" not in keep:
            p.unlink()
    return sorted(_run_jobs(jobs, workers), key=lambda r: r["path"])


# --- hashing --------------------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _walk(root: Path, warn=None):
    """Relative paths of regular files (links followed for files, never for directories: a linked directory is
    skipped with a warning), pruning excluded trees."""
    for d, dirs, files in os.walk(root):
        rel_d = Path(d).relative_to(root).as_posix()
        rel_d = "" if rel_d == "." else rel_d
        keep = []
        for x in sorted(dirs):
            r = f"{rel_d}/{x}" if rel_d else x
            if x.startswith(".") or (not rel_d and x in _EXCLUDED_TOP) or r in ("bench/sets/cache", "bench/regress/last"):
                continue
            if (Path(d) / x).is_symlink():
                if warn:
                    warn(f"warning: {r} is a linked directory: not part of the release (copy it in place)")
                continue
            keep.append(x)
        dirs[:] = keep
        for f in sorted(files):
            p = Path(d) / f
            if p.is_file():
                yield f"{rel_d}/{f}" if rel_d else f


def list_files(root: Path, paper_ids: set, *, workers: int = 1, stamps: dict | None = None, warn=None) -> list[dict]:
    """Every file of the release with its tier, bytes and sha256 (hashed on ``workers`` threads), sorted by path.
    ``stamps`` (a dict) receives ``{path: (size, mtime_ns)}`` as hashed (the stage's quick self-verify)."""
    root = Path(root)
    todo = []
    for rel in _walk(root, warn):
        t = tier_of(rel, paper_ids)
        if t is not None:
            todo.append((rel, t))

    def one(item):
        rel, (tier, slug) = item
        p = root / rel
        st = p.stat()
        e = {"path": rel, "bytes": st.st_size, "sha256": _sha256_file(p), "tier": tier}
        if slug:
            e["slug"] = slug
        if rel.startswith(MUTABLE_PREFIXES):
            e["mutable"] = True
        return e, (st.st_size, st.st_mtime_ns)

    with ThreadPoolExecutor(max(1, workers)) as ex:
        res = list(ex.map(one, todo))
    if stamps is not None:
        stamps.update({e["path"]: s for e, s in res})
    return sorted((e for e, _ in res), key=lambda e: e["path"])


def tree_sha256(files: list[tuple[str, str]]) -> str:
    """sha256 over ``<path>\\t<sha256>\\n`` lines of a tree, sorted by path."""
    h = hashlib.sha256()
    for rel, sha in sorted(files):
        h.update(f"{rel}\t{sha}\n".encode("utf-8"))
    return h.hexdigest()


def _figure_files(root: Path, pid: str) -> list[Path]:
    d = root / "papers" / pid / "figures"
    return sorted(f for f in d.rglob("*") if f.is_file()) if d.is_dir() else []


def figure_trees(root: Path, paper_ids: list[str], *, workers: int = 1, size: int = TAR_PAPERS) -> list[dict]:
    """One ``T5`` entry per paper shard that has figures: ``figures/shard-NNNN`` with the tree hash of its files."""
    root = Path(root)
    out = []
    with ThreadPoolExecutor(max(1, workers)) as ex:
        for i, ids in enumerate(_shards(sorted(paper_ids), size)):
            files = [(f.relative_to(root).as_posix(), f) for pid in ids for f in _figure_files(root, pid)]
            if not files:
                continue
            shas = list(ex.map(lambda x: _sha256_file(x[1]), files))
            out.append({"path": f"figures/shard-{i:04d}", "kind": "tree", "tier": "T5",
                        "bytes": sum(f.stat().st_size for _, f in files), "n_files": len(files),
                        "sha256": tree_sha256([(r, s) for (r, _), s in zip(files, shas)]),
                        "papers": [pid for pid in ids if _figure_files(root, pid)]})
    return out


# --- defaults ---------------------------------------------------------------------------------------

def _json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def sweeps_status(root: Path, cfg: dict) -> tuple[str, str]:
    """``(status, detail)``: ``final`` (every recorded sweep of ``bench/sweeps/state.json`` final), ``not final``,
    ``emitted`` (no own sweeps; ``index.json`` carries the adopted values from ``sweep emit-config``, which refuses
    while a sweep is open) or ``absent`` (no sweep ran and none was emitted)."""
    from ..findbench.sweep import FINAL, STATE_FILE
    st = _json(Path(root) / STATE_FILE)
    if isinstance(st, dict) and st.get("sweeps"):
        open_ = sorted(k for k, v in st["sweeps"].items() if (v or {}).get("status") not in FINAL)
        if open_:
            return "not final", f"sweeps not final: {open_}"
        return "final", f"{len(st['sweeps'])} sweeps final"
    if cfg.get("sweeps_adopted") is not None:
        return "emitted", "adopted values from the emitted config (index.json sweeps_adopted)"
    return "absent", "no sweep has run (bench/sweeps/state.json) and index.json carries no emitted sweep values"


def _rerank_of(choice) -> dict | None:
    """``{model, pool}`` from the ladder's rerank choice (a variant name ``rerank-<model>@<pool>``)."""
    if isinstance(choice, dict) and choice.get("model"):
        return {"model": choice["model"], "pool": choice.get("pool")}
    m = re.fullmatch(r"rerank-(.+)@(\d+)", choice) if isinstance(choice, str) else None
    return {"model": m.group(1), "pool": int(m.group(2))} if m else None


def _lists_by_target(lists) -> dict | None:
    if not lists:
        return None
    from ..corpus.search import _APPLIES, TARGETS
    out = {}
    for t in (None, *TARGETS):
        got = [x for x in lists if x in _APPLIES[t]]
        if got:
            out[t or "record"] = got
    return out or None


def _vector_form(dims, precision) -> dict | None:
    if dims is None and precision in (None, "float16"):
        return None
    return {"dims": dims, "dtype": "int8" if precision == "int8" else "float16"}


def _apply_lists(base: list | None, values: dict) -> list | None:
    """Sweep ``lists.<name>`` booleans (S-T) applied to a list set: true adds, false removes."""
    keys = {k[len("lists."):]: v for k, v in values.items() if k.startswith("lists.")}
    if not keys:
        return None
    out = list(base or ["chunk-bm25", "chunk-dense"])
    for name, on in sorted(keys.items()):
        if on and name not in out:
            out.append(name)
        if not on and name in out:
            out.remove(name)
    return out


def _layer_full(d: dict) -> dict:
    """The full release's defaults (a sample's base, ``sample_of.defaults``) as layer fields."""
    lists = d.get("lists")
    if isinstance(lists, dict):
        lists = lists.get("paper") or lists.get("record")
    return {"embedder": d.get("embedder"), "vector_form": d.get("vector_form"), "text_form": d.get("text_form"),
            "first_stage": d.get("first_stage"), "lists": lists, "card_profile": d.get("card_profile"),
            "rerank": d.get("rerank"), "results": d.get("results"), "params": d.get("params")}


def _layer_chosen(c: dict) -> dict:
    fs = c.get("first_stage")
    return {"embedder": c.get("arm"), "text_form": c.get("text_form"), "first_stage": _FS_MAP.get(fs, fs),
            "lists": c.get("lists"), "card_profile": c.get("card_profile"), "rerank": _rerank_of(c.get("rerank")),
            "results": c.get("results") if c.get("results") in ("tuples", "rows") else None}


def _layer_adopted(v: dict) -> dict:
    fs = v.get("first_stage")
    return {"embedder": v.get("embedder"), "vector_form": v.get("vector_form"), "text_form": v.get("text_form"),
            "first_stage": _FS_MAP.get(fs, fs), "lists": v.get("lists"), "card_profile": v.get("card_profile"),
            "params": v.get("params") or None}


def _layer_sweeps(ad: dict, lists_base) -> dict:
    vals = ad.get("values") or {}
    rr = None
    if vals.get("rerank_model"):
        rr = {"model": vals["rerank_model"], "pool": vals.get("rerank_pool")}
    vf = _vector_form(vals.get("dims"), vals.get("precision")) if ("dims" in vals or "precision" in vals) else None
    return {"embedder": vals.get("embedder"), "vector_form": vf, "text_form": vals.get("text_form"),
            "first_stage": vals.get("ann.type"), "lists": _apply_lists(lists_base, vals),
            "card_profile": vals.get("card_profile"), "rerank": rr, "params": ad.get("params") or None}


FIELDS = ("embedder", "vector_form", "text_form", "first_stage", "lists", "card_profile", "rerank", "results", "params")


def release_defaults(root: Path, cfg: dict) -> dict:
    """``release.json: defaults``, one precedence rule for every field (ruling, PKG-184 review): the full release's
    defaults (a sample built with ``--sample-of``: ``index.json: sample_of.defaults``) are the base, the bench
    choices (``reports/bench.json: numbers.chosen``, else ``bench/ladder.json: chosen``) override them, the
    regression pack's ``adopted`` variant overrides those, and the sweeps' adopted values and params
    (``bench/sweeps/state.json``, else ``index.json: sweeps_adopted``) override last. A field no layer sets falls
    back to ``index.json`` (``embedders[0]``) or the only vector set. ``source.<field>`` names the layer used.

    Consent (deny by default): ``hosted_fallback`` and ``rerank_hosted_fallback`` are always written ``null``; the
    registry's fallbacks are recorded as ``*_candidate`` for a human to enable with ``defaults set``."""
    root = Path(root)
    from ..findbench.ladder import STATE_FILE as LADDER
    from ..findbench.sweep import STATE_FILE as SWEEPS
    rep = _json(root / "reports" / "bench.json") or {}
    chosen = ((rep.get("numbers") or {}).get("chosen") if isinstance(rep, dict) else None) or \
        ((_json(root / LADDER) or {}).get("chosen") or {})
    pack = _json(root / "bench" / "regress" / "variants.json") or {}
    adopted = next((v for v in pack.get("variants") or [] if v.get("name") == "adopted"), None) or {}
    sw = _json(root / SWEEPS) or {}
    sw_adopted = (sw.get("adopted") or {}) if isinstance(sw, dict) else {}
    sweeps_src = "sweeps state" if (sw_adopted.get("values") or sw_adopted.get("params")) else None
    if not sweeps_src and cfg.get("sweeps_adopted"):
        sw_adopted, sweeps_src = cfg["sweeps_adopted"], "sweeps emitted (index.json)"
    full = (cfg.get("sample_of") or {}).get("defaults") if isinstance(cfg.get("sample_of"), dict) else None
    out: dict = {f: None for f in FIELDS}
    source: dict = {}
    layers = [("full release", _layer_full(full) if isinstance(full, dict) else {}), ("bench", _layer_chosen(chosen)),
              ("regress adopted", _layer_adopted(adopted))]
    for name, layer in layers:
        for f, v in layer.items():
            if v is not None:
                out[f], source[f] = copy.deepcopy(v), name
    if sweeps_src:
        for f, v in _layer_sweeps(sw_adopted, out["lists"]).items():
            if v is not None:
                out[f], source[f] = copy.deepcopy(v), sweeps_src
    if out["embedder"] is None:
        embedders = cfg.get("embedders") or []
        sets = sorted({(_json(m) or {}).get("model_id") for m in (root / "vectors").glob("*/meta.json")
                       if (_json(m) or {}).get("shards") and ((_json(m) or {}).get("text_form") or "hdr") == "hdr"
                       and not (_json(m) or {}).get("variant")} - {None})
        if embedders:
            out["embedder"], source["embedder"] = embedders[0], "index.json"
        elif len(sets) == 1:
            out["embedder"], source["embedder"] = sets[0], "only vector set"
    if out["embedder"] and not out["text_form"]:
        out["text_form"] = "hdr"
    _normalise_vector_form(out)
    results_note = None
    res_man = _json(root / "state" / "results.json") or {}
    if out["results"] == "tuples" and not (res_man.get("status") == "done" and res_man.get("gate") == "pass"):
        out["results"], results_note = "rows", "tuples was chosen, but the results stage has not passed on this build"
    out["results"] = out["results"] or "rows"
    candidate = rr_candidate = None
    if out["embedder"]:
        try:
            from ..corpus import models
            sp = models.spec(out["embedder"])
            candidate = sp.hosted_fallback if sp.local else None
        except ValueError:
            candidate = None
    if out["rerank"]:
        from ..corpus.rerank import RERANK_MODELS
        rr_candidate = getattr(RERANK_MODELS.get(out["rerank"].get("model")), "hosted_fallback", None)
    srep = _json(root / "reports" / "sweeps.json") or {}
    sweeps_sha = ((srep.get("numbers") or {}).get("sweeps_sha256") if isinstance(srep, dict) else None) \
        or cfg.get("sweeps_sha256")
    out.update(lists=_lists_by_target(out["lists"]), reranker=(out["rerank"] or {}).get("model"),
               sweeps_sha256=sweeps_sha, hosted_fallback=None, hosted_fallback_candidate=candidate,
               rerank_hosted_fallback=None, rerank_hosted_fallback_candidate=rr_candidate, source=source)
    if results_note:
        out["results_note"] = results_note
    out["build"], out["not_applied"] = _build_facts(root, out, sw_adopted.get("values") or {} if sweeps_src else {},
                                                    sample=bool(cfg.get("sample")))
    return out


def default_vector_set(d: dict) -> str | None:
    """The vector set ``release.json: defaults`` names (``<slug>[~form][@dims][.i8]``, the rule of
    ``index.adopted.vector_set``)."""
    from .adopted import set_name
    if not d.get("embedder"):
        return None
    vf = d.get("vector_form") or {}
    return set_name(d["embedder"], d.get("text_form") or "hdr", vf.get("dims") or None, vf.get("dtype") == "int8")


def _normalise_vector_form(out: dict) -> None:
    """A width equal to the model's native one (or ``native``) is no cut; float16 at native width is no form."""
    vf = out.get("vector_form")
    if not isinstance(vf, dict):
        return
    dims = vf.get("dims")
    native = None
    if out.get("embedder"):
        try:
            from ..corpus import models
            native = models.spec(out["embedder"]).native_dim
        except ValueError:
            native = None
    if dims == "native" or (native and dims == native):
        vf = {**vf, "dims": None}
    out["vector_form"] = None if vf.get("dims") is None and vf.get("dtype", "float16") == "float16" else vf


def _build_facts(root: Path, out: dict, vals: dict, *, sample: bool = False) -> tuple[dict, list]:
    """``(build, not_applied)`` (PKG-188, R8): what the build's default output really is — the tokenizer and chunking
    the ``lex`` / ``chunk`` reports echo, the default vector set when it exists with shards, the first stage built
    under ``ann/<set>/<type>/`` — and every adopted value it does not apply. Each entry has a ``severity``
    (``blocking``; ``advisory`` for a tuned IVF build the sample's rows forced to clamp: "clamped for sample size")."""
    lex = (_json(root / "reports" / "lex.json") or {}).get("params") or {}
    chk = (_json(root / "reports" / "chunk.json") or {}).get("params") or {}
    tok = lex.get("tokenizer") if (root / "corpus.sqlite").is_file() else None
    ck = chk.get("chunking")
    chunking = {"max_tokens": ck.get("max_tokens"), "overlap": ck.get("overlap")} if isinstance(ck, dict) else None
    vset = default_vector_set(out)
    vmeta = _json(root / "vectors" / vset / "meta.json") if vset else None
    have_set = bool(isinstance(vmeta, dict) and vmeta.get("shards"))
    fs = out.get("first_stage")
    fs_type, _, fs_key = fs.partition("/") if isinstance(fs, str) else (None, "", "")
    fs_key = fs_key or (out.get("params") or {}).get("ann_key") or None  # the tuned build, when the params name it
    fs_build = None
    if vset and fs_type in ("hnsw", "binary", "ivfpq"):
        if fs_key:  # that exact build, never another of the same type (review item 1)
            fs_build = f"{fs_type}/{fs_key}" if (root / "ann" / vset / fs_type / fs_key / "meta.json").is_file() \
                else None
        else:
            metas = sorted((root / "ann" / vset / fs_type).glob("*/meta.json"))
            fs_build = f"{fs_type}/{metas[0].parent.name}" if metas else None
    build = {"tokenizer": tok, "chunking": chunking, "vector_set": vset if have_set else None,
             "first_stage_build": fs_build}
    miss: list = []
    if vset and fs_key and fs_build is None:  # the plain instance's released tuned build, clamped (stage_ann notes)
        ab = (_json(root / "ann" / vset / "meta.json") or {}).get("adopted_build") or {}
        if ab.get("type") == fs_type and ab.get("adopted_key") == fs_key and ab.get("built_key") and \
                (root / "ann" / vset / fs_type / ab["built_key"] / "meta.json").is_file():
            fs_build = build["first_stage_build"] = f"{fs_type}/{ab['built_key']}"
            build.update(adopted_key=fs_key, built_key=ab["built_key"])
            miss.append({"field": "first_stage", "adopted": f"{fs_type}/{fs_key}", "effective": fs_build,
                         "severity": "advisory" if sample else "blocking",
                         "why": "clamped for sample size" if sample else
                         f"only the clamped {fs_build} is built (run the S-N sweep on this build)"})
    if vals.get("tokenizer") is not None and vals["tokenizer"] != tok:
        miss.append({"field": "tokenizer", "adopted": vals["tokenizer"], "effective": tok,
                     "why": "corpus.sqlite is not built with the adopted tokenizer (run lex --redo after the adoption)"
                     if tok else "no corpus.sqlite with a lex report"})
    if "chunk.max_tokens" in vals or "chunk.overlap" in vals:
        want = {"max_tokens": vals.get("chunk.max_tokens", 400), "overlap": float(vals.get("chunk.overlap", 0.0))}
        if chunking is None or (int(chunking["max_tokens"] or 0), float(chunking["overlap"] or 0.0)) != (
                int(want["max_tokens"]), want["overlap"]):
            miss.append({"field": "chunking", "adopted": want, "effective": chunking,
                         "why": "chunks/ is not made with the adopted chunking (run chunk --redo, then lex, embed …)"})
    if vset and not have_set:
        miss.append({"field": "vector_set", "adopted": vset, "effective": None,
                     "why": f"vectors/{vset}/ is missing or has no shards (run derive / embed)"})
    if vset and fs_type in ("hnsw", "binary", "ivfpq") and fs_build is None:
        where = f"ann/{vset}/{fs_type}/{fs_key}/" if fs_key else f"ann/{vset}/{fs_type}/"
        miss.append({"field": "first_stage", "adopted": f"{fs_type}/{fs_key}" if fs_key else fs, "effective": None,
                     "why": f"no build {where} (run ann --adopted --types {fs_type}"
                            + ("; on a --sample-of build `run ann --adopted` also builds the full release's tuned key; "
                               "on the full build the S-N sweep builds it" if fs_key else "") + ")"})
    for x in miss:
        x.setdefault("severity", "blocking")
    lists = out.get("lists") or {}
    flat = lists if isinstance(lists, list) else [x for v in lists.values() for x in (v or [])]
    if "card-dense" in flat and (out.get("vector_form") or {}).get("dims"):
        miss.append({"field": "lists", "adopted": "card-dense", "effective": None,
                     "why": f"card vectors are stored at the model's native width; the query is cut to "
                            f"{out['vector_form']['dims']} dimensions for vectors/{vset}, so card-dense would be "
                            f"degraded (a follow-up package derives card vectors)"})
    return build, miss


def sweeps_record(root: Path, cfg: dict) -> dict | None:
    """``release.json: sweeps`` (PKG-188, R15): ``{status, dropped_arms: {sweep: {arm: {profile, reason}}}, blocked:
    {sweep: why}, unsupported_profiles: {P: {reason, source}}}`` merged from the build's own ``bench/sweeps/state.json``
    and ``index.json`` (``sweeps_adopted.dropped_arms`` and ``unsupported_profiles``, emitted by ``sweep emit-config``;
    a ``--sample-of`` build carries the full build's); None when the three maps are empty."""
    from ..findbench.sweep import STATE_FILE
    from .unsupported import index_marks
    st = _json(Path(root) / STATE_FILE)
    st = st if isinstance(st, dict) else {}
    own = st.get("sweeps") or {}
    sa = cfg.get("sweeps_adopted") if isinstance(cfg.get("sweeps_adopted"), dict) else {}
    dropped = {k: dict(v) for k, v in sorted((sa.get("dropped_arms") or {}).items()) if v}
    for sid, rec in sorted(own.items()):
        if (rec or {}).get("dropped"):
            dropped[sid] = dict(rec["dropped"])
    blocked = {sid: rec.get("why") for sid, rec in sorted(own.items()) if (rec or {}).get("status") == "blocked"}
    marks = {**index_marks(cfg), **(st.get("unsupported_profiles") or {})}
    marks = {k: marks[k] for k in sorted(marks)}
    if not (dropped or blocked or marks):
        return None
    return {"status": sweeps_status(root, cfg)[0], "dropped_arms": dropped, "blocked": blocked,
            "unsupported_profiles": marks}


# --- identity follow-up (addendum C-rules PKG-175) -----------------------------------------------------

def tuple_count(root: Path) -> int | None:
    """Grounded result tuples in ``enrich.sqlite`` (PKG-182: ``fact`` rows of the facts profile); None: no table."""
    p = Path(root) / "enrich.sqlite"
    if not p.is_file():
        return None
    import sqlite3
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        return int(con.execute("SELECT count(*) FROM fact WHERE source = 'facts'").fetchone()[0])
    except sqlite3.Error:
        return None
    finally:
        con.close()


def stray_versions(root: Path, paper_ids: set) -> list[str]:
    """``paper_id`` of local (parsed) catalog versions whose paper is not kept any more: ``in_corpus`` would
    count them. ``identity`` removes them; the release refuses while any is left."""
    p = Path(root) / "catalog.sqlite"
    if not p.is_file():
        return []
    import sqlite3
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT DISTINCT paper_id FROM version WHERE kind = 'local' AND paper_id IS NOT NULL "
                           "AND paper_id != ''").fetchall()
    except sqlite3.Error:
        return []
    finally:
        con.close()
    return sorted(r[0] for r in rows if r[0] not in paper_ids)


# --- release.json ---------------------------------------------------------------------------------

def hashed(e: dict) -> bool:
    """Entries the release hash and ``verify`` hold fixed: not mutable (local tools rewrite them) and not R0 (reports
    and logs, which carry wall-clock values); a change to the others is a note."""
    return not e.get("mutable") and e.get("tier") != "R0"


def release_sha256(rel: dict) -> str:
    body = {k: v for k, v in rel.items() if k not in _HASH_EXCLUDE}
    body["files"] = [e for e in rel.get("files") or [] if isinstance(e, dict) and hashed(e)]
    for k in ("counts", "tiers"):  # sizes of R0 / mutable files are not part of the identity either
        body.pop(k, None)
    if "defaults_released" in rel:
        body["defaults"] = rel["defaults_released"]
    return hashlib.sha256(dumps_line(body).encode("utf-8")).hexdigest()


def _tiers(files: list[dict], kind: str) -> dict:
    out: dict = {}
    for e in files:
        t = out.setdefault(e["tier"], {"files": 0, "bytes": 0})
        t["files"] += 1
        t["bytes"] += int(e.get("bytes") or 0)
        if e["tier"] == "T3":
            s = t.setdefault("sets", {}).setdefault(e["slug"], {"files": 0, "bytes": 0})
            s["files"] += 1
            s["bytes"] += int(e.get("bytes") or 0)
        if e.get("unpacked_bytes"):
            t["unpacked_bytes"] = t.get("unpacked_bytes", 0) + int(e["unpacked_bytes"])
    for k, t in out.items():
        t["default"] = kind == "sample" and k in DEFAULT_SAMPLE_TIERS
    return dict(sorted(out.items()))


def _stages(root: Path) -> dict:
    out = {}
    for p in sorted((Path(root) / "state").glob("*.json")):
        m = _json(p)
        if isinstance(m, dict) and m.get("stage") and m.get("stage") != "release":
            out[m["stage"]] = m.get("gate") if m.get("status") == "done" else (m.get("status") or "unknown")
    return out


def _models(root: Path, cfg: dict) -> dict:
    sets = {}
    for m in sorted((Path(root) / "vectors").glob("*/meta.json")):
        d = _json(m) or {}
        sets[m.parent.name] = {k: d.get(k) for k in ("model_id", "dim", "text_form", "variant", "provider")}
    return {"embedders": list(cfg.get("embedders") or []), "reranker": cfg.get("reranker"),
            "vector_sets": sets, "registry": cfg.get("models") or {}}


def build_release(root: Path, cfg: dict, *, files: list[dict], defaults: dict, counts: dict,
                  gates: dict | None = None, sweeps: dict | None = None) -> dict:
    """The ``release.json`` object (``created`` set now; ``release_sha256`` computed)."""
    from .layout import git_commit
    kind = "sample" if cfg.get("sample") else "full"
    rel = {"schema": RELEASE_SCHEMA, "build_id": cfg.get("build_id"), "kind": kind,
           "sample_of": (cfg.get("sample_of") or {}).get("build_id") if isinstance(cfg.get("sample_of"), dict)
           else cfg.get("sample_of"),
           "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "git_commit": git_commit(),
           "vllm_version": cfg.get("vllm_version") or "", "counts": counts, "models": _models(root, cfg),
           "stages": _stages(root), "defaults": defaults, "gates": gates or {}, "files": files,
           "tiers": _tiers(files, kind),
           "default_pull": list(DEFAULT_SAMPLE_TIERS) if kind == "sample" else None}
    if sweeps is not None:  # PKG-188: dropped arms, blocked sweeps, unsupported profiles (only with content)
        rel["sweeps"] = sweeps
    if isinstance(cfg.get("sample_of"), dict):
        rel["sample_of_detail"] = cfg["sample_of"]
    if kind == "sample":
        rel["statistics_note"] = SAMPLE_STATS_NOTE
    rel["release_sha256"] = release_sha256(rel)
    rel["release"] = f"{rel['build_id']}-{rel['release_sha256'][:12]}"
    return rel


def load_release(root: Path) -> dict | None:
    d = _json(Path(root) / RELEASE_FILE)
    return d if isinstance(d, dict) and d.get("schema") == RELEASE_SCHEMA else None


def default_pull_set(rel: dict, tiers=None, models=None) -> list[dict]:
    """The entries to pull: ``tiers`` (default: the release's ``default_pull``; T3 limited to ``models``' sets)."""
    want = set(tiers or rel.get("default_pull") or [])
    sets = set(models or [])
    out = []
    for e in rel.get("files") or []:
        if e["tier"] not in want:
            continue
        if e["tier"] == "T3" and sets and e.get("slug") not in sets:
            continue
        out.append(e)
    return out


def file_list_text(entries: list[dict]) -> str:
    """An ``rsync --files-from`` list: ``release.json`` first, then the entries' paths (tree entries excluded)."""
    return RELEASE_FILE + "\n" + "".join(e["path"] + "\n" for e in entries if e.get("kind") != "tree")


# --- verify -------------------------------------------------------------------------------------------

def _tree_now(root: Path, e: dict) -> str | None:
    files = []
    for pid in e.get("papers") or []:
        for f in _figure_files(root, pid):
            files.append((f.relative_to(root).as_posix(), _sha256_file(f)))
    return tree_sha256(files) if files else None


def verify(root: Path, *, tiers: set | None = None, workers: int = 4, stamps: dict | None = None,
           sizes_only: bool = False) -> dict:
    """Re-hash the release's files (``tiers``: only these tier keys, e.g. the present tiers of a pulled copy).
    ``stamps`` (``{path: (size, mtime_ns)}``): compare size and mtime instead of re-hashing (the stage's quick
    self-check right after hashing). Returns ``{ok, release_sha256_ok, checked, bad: [{path, reason}], changed:
    [{path, reason} of unhashed (mutable / R0) files that changed], skipped}``. Every entry is validated first
    (``unsafe_entry``): an unsafe one is never opened and fails."""
    root = Path(root)
    rel = load_release(root)
    if rel is None:
        return {"ok": False, "error": f"no {RELEASE_FILE} ({RELEASE_SCHEMA}) in {root}", "bad": [], "checked": 0}
    sha_ok = release_sha256(rel) == rel.get("release_sha256")
    todo, skipped = [], 0
    for e in rel.get("files") or []:
        if tiers is not None and tier_key(e) not in tiers:
            skipped += 1
            continue
        todo.append(e)

    def one(e):
        why = unsafe_entry(e)
        if why:
            return e, why
        p = root / e["path"]
        if e.get("kind") == "tree":
            if sizes_only:
                return e, None
            got = _tree_now(root, e)
            return e, (None if got == e["sha256"] else ("missing" if got is None else "sha256 differs"))
        if not p.is_file():
            return e, "missing"
        st = p.stat()
        if st.st_size != e["bytes"]:
            return e, f"size {st.st_size}, release.json says {e['bytes']}"
        if sizes_only:
            return e, None
        if stamps is not None and e["path"] in stamps:
            return e, None if (st.st_size, st.st_mtime_ns) == tuple(stamps[e["path"]]) else "changed since hashed"
        return e, None if _sha256_file(p) == e["sha256"] else "sha256 differs"

    with ThreadPoolExecutor(max(1, workers)) as ex:
        res = list(ex.map(one, todo))
    bad = [{"path": str(e.get("path")), "tier": tier_key(e), "reason": why} for e, why in res
           if why and (hashed(e) or why.startswith("unsafe"))]
    changed = [{"path": e["path"], "reason": why} for e, why in res if why and not hashed(e)
               and not why.startswith("unsafe")]
    return {"ok": sha_ok and not bad, "release_sha256_ok": sha_ok, "release_sha256": rel.get("release_sha256"),
            "build_id": rel.get("build_id"), "kind": rel.get("kind"), "checked": len(todo), "bad": bad,
            "notes": changed, "skipped": skipped}


# --- defaults set ---------------------------------------------------------------------------------

def _parse_value(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return text


def set_default(root: Path, key: str, value, *, reason: str | None = None) -> dict:
    """Edit ``release.json: defaults.<key>`` (dotted) on this copy: ``release_sha256`` is kept (it covers the
    released defaults, stored once under ``defaults_released``); ``defaults_edited_at`` and an edit line are
    recorded. ``value`` given as text is read as JSON when it parses (``null``, numbers, objects), else a string."""
    root = Path(root)
    rel = load_release(root)
    if rel is None:
        raise FileNotFoundError(f"no {RELEASE_FILE} in {root}")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z0-9_@~+.-]+)*", key or ""):
        raise ValueError(f"bad defaults key {key!r}")
    val = _parse_value(value) if isinstance(value, str) else value
    rel.setdefault("defaults_released", copy.deepcopy(rel.get("defaults") or {}))
    d = rel.setdefault("defaults", {})
    path = key.split(".")
    cur = d
    for p in path[:-1]:
        if not isinstance(cur.get(p), dict):
            cur[p] = {}
        cur = cur[p]
    old = cur.get(path[-1])
    cur[path[-1]] = val
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rel["defaults_edited_at"] = stamp
    rel.setdefault("defaults_edits", []).append({"key": key, "from": old, "to": val, "at": stamp,
                                                 **({"reason": reason} if reason else {})})
    write_json_atomic(root / RELEASE_FILE, rel)
    return {"key": key, "from": old, "to": val, "release_sha256": rel.get("release_sha256"),
            "defaults_edited_at": stamp}


def record_gate(root: Path, name: str, value: dict) -> None:
    """``release.json: gates.<name>`` on this copy (gates are outside ``release_sha256``)."""
    rel = load_release(root)
    if rel is None:
        return
    rel.setdefault("gates", {})[name] = value
    write_json_atomic(Path(root) / RELEASE_FILE, rel)


# --- sample of a full build ----------------------------------------------------------------------------

_SAMPLE_OWN = ("schema", "build_id", "created", "git_commit", "parsed_roots", "expected_papers", "sample", "seed",
               "shard_papers", "workers", "sample_of")


def link_sample(cfg: dict, full_dir: Path) -> dict:
    """``init --sample-of DIR``: the sample's ``index.json`` takes every setting of the full build's (models,
    embedders, variants, gates, the emitted sweep values, …) except its own build keys, and records
    ``sample_of = {build_id, index_sha256, release_sha256, defaults}`` of the full build (its release's defaults are
    the base of the sample's, ``release_defaults``)."""
    full_dir = Path(full_dir)
    full = read_config(full_dir)
    if full.get("sample"):
        raise ValueError(f"{full_dir} is itself a sample build ({full.get('build_id')}); --sample-of needs the full one")
    out = dict(cfg)
    for k, v in full.items():
        if k not in _SAMPLE_OWN:
            out[k] = copy.deepcopy(v)
    rel = load_release(full_dir)
    out["sample_of"] = {"build_id": full.get("build_id"),
                        "index_sha256": hashlib.sha256((full_dir / "index.json").read_bytes()).hexdigest(),
                        "release_sha256": (rel or {}).get("release_sha256"),
                        "defaults": copy.deepcopy((rel or {}).get("defaults_released") or (rel or {}).get("defaults"))}
    return out


def write_release(root: Path, rel: dict) -> None:
    write_json_atomic(Path(root) / RELEASE_FILE, rel)
    if rel.get("kind") == "sample":
        write_text_atomic(Path(root) / "release-files-sample.txt", file_list_text(default_pull_set(rel)))
