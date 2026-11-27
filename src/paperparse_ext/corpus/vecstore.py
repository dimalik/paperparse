"""Vector shards outside SQLite: ``vectors/<slug>/`` of an index (design §2.2, §4.3; PKG-173).

Layout of one vector set::

    meta.json                 {model_id, dim, dtype, n, shards: [{name, n, sha256, ids_sha256, …}], text_form,
                               vllm_version, …}
    <name>.f16.npy            float16 [n, dim], L2-normalised rows, row order = record order
    <name>.ids.npy            |S24 [n], the records' chunk ids

PKG-174 adds two more groups of the same file pair, listed under their own ``meta.json`` keys (the
``shards`` list, ``n`` and the files of PKG-173 are unchanged): ``deltas`` (``delta-NNNN``: rows
embedded after the set was built, e.g. papers added later) and ``extra`` (``extra-NNNN``: delta rows
that ``compact`` folded in). Row numbers run over ``shards`` (name order), then ``extra``, then
``deltas`` (list order); ``tombstones.npy`` (sorted int64 row numbers) masks rows of records that
were re-parsed or deleted.

A shard counts only when it is listed in ``meta.json`` and both files exist. Every file is written
under ``.<file>.tmp-<pid>`` and renamed; ``meta.json`` is rewritten (atomically) after the two shard
files, so a run killed in between leaves an unlisted shard that the next run writes again.
Temporary files of dead processes are removed when the store is opened (the index's own cleanup
looks only one directory deep). No wall-clock value is written; equal input gives equal bytes.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
from pathlib import Path

import numpy as np

__all__ = ["VecStore", "ID_DTYPE", "VEC_DTYPE", "npy_bytes", "PART_GROUPS"]

ID_DTYPE = "S24"
VEC_DTYPE = "float16"
_TMP_RE = re.compile(r"^\..+\.tmp-(\d+)$")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
PART_GROUPS = ("shards", "extra", "deltas")  # row order of a vector set (PKG-174)
_GROUP_PREFIX = {"extra": "extra", "deltas": "delta"}


def npy_bytes(m: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, m, allow_pickle=False)
    return buf.getvalue()


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _pid_alive(pid: int) -> bool:
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class VecStore:
    """One vector set (``vectors/<slug>[+form]/``)."""

    def __init__(self, dir: str | Path, *, create: bool = False):
        self.dir = Path(dir)
        if create:
            self.dir.mkdir(parents=True, exist_ok=True)
        self.removed_tmp = self.cleanup_tmp()

    # --- meta ---------------------------------------------------------------------------------

    @property
    def meta_path(self) -> Path:
        return self.dir / "meta.json"

    def meta(self) -> dict:
        try:
            d = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return d if isinstance(d, dict) else {}

    def set_meta(self, **fields) -> dict:
        """Update top-level ``meta.json`` fields (``shards`` and ``n`` are kept by ``write_shard``)."""
        m = self.meta()
        m.update(fields)
        self._write_meta(m)
        return m

    def _write_meta(self, m: dict) -> None:
        m["shards"] = sorted(m.get("shards") or [], key=lambda s: s["name"])
        m["n"] = sum(int(s["n"]) for s in m["shards"])
        m.setdefault("dtype", VEC_DTYPE)
        self.dir.mkdir(parents=True, exist_ok=True)
        _write_atomic(self.meta_path, (json.dumps(m, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode())

    # --- shards -------------------------------------------------------------------------------

    def vec_path(self, name: str) -> Path:
        return self.dir / f"{name}.f16.npy"

    def ids_path(self, name: str) -> Path:
        return self.dir / f"{name}.ids.npy"

    def shards(self) -> list[dict]:
        """Listed shards whose two files exist, in name order."""
        return [s for s in self.meta().get("shards") or []
                if self.vec_path(s["name"]).is_file() and self.ids_path(s["name"]).is_file()]

    def shard(self, name: str) -> dict | None:
        for s in self.shards():
            if s["name"] == name:
                return s
        return None

    def write_shard(self, name: str, ids, vecs: np.ndarray, **info) -> dict:
        """Write one shard (replacing an earlier one of that name) and list it in ``meta.json``.
        ``ids``: chunk ids (str or bytes, ≤ 24 bytes); ``vecs``: ``[n, dim]``, stored as float16.
        Extra ``info`` (counts) is kept in the shard's meta entry. Returns that entry."""
        if not _NAME_RE.match(name):
            raise ValueError(f"bad shard name {name!r}")
        raw = [i.encode("ascii") if isinstance(i, str) else bytes(i) for i in ids]
        if any(len(i) > 24 or not i for i in raw):
            raise ValueError("chunk ids are 1 to 24 bytes")
        idarr = np.asarray(raw, dtype=ID_DTYPE).reshape(len(raw))
        v = np.ascontiguousarray(np.asarray(vecs, dtype=np.float16))
        if v.ndim != 2 or v.shape[0] != idarr.shape[0]:
            if not (v.size == 0 and idarr.shape[0] == 0):
                raise ValueError(f"vectors {v.shape} do not match {idarr.shape[0]} ids")
        m = self.meta()
        dim = int(v.shape[1]) if v.ndim == 2 and v.shape[0] else int(m.get("dim") or 0)
        if v.ndim != 2:
            v = np.zeros((0, dim), dtype=np.float16)
        if m.get("dim") and v.shape[0] and int(m["dim"]) != dim:
            raise ValueError(f"shard width {dim} differs from the set's {m['dim']}")
        self.dir.mkdir(parents=True, exist_ok=True)
        vb, ib = npy_bytes(v), npy_bytes(idarr)
        _write_atomic(self.ids_path(name), ib)
        _write_atomic(self.vec_path(name), vb)
        entry = {"name": name, "n": int(idarr.shape[0]), "sha256": _sha(vb), "ids_sha256": _sha(ib), **info}
        m = self.meta()
        m["shards"] = [s for s in m.get("shards") or [] if s["name"] != name] + [entry]
        if dim:
            m["dim"] = dim
        self._write_meta(m)
        return entry

    def open_shard(self, name: str, *, mmap: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """``(ids, vectors)``; vectors as a read-only memory map (``mmap=False``: in memory)."""
        ids = np.load(self.ids_path(name), allow_pickle=False)
        vecs = np.load(self.vec_path(name), mmap_mode="r" if mmap else None, allow_pickle=False)
        return ids, vecs

    def remove_shard(self, name: str) -> None:
        for p in (self.vec_path(name), self.ids_path(name)):
            p.unlink(missing_ok=True)
        m = self.meta()
        if m:
            m["shards"] = [s for s in m.get("shards") or [] if s["name"] != name]
            self._write_meta(m)

    # --- PKG-174: parts in row order, deltas, extra, tombstones ---------------------------------

    def parts(self) -> list[dict]:
        """Every listed part whose two files exist, in row order: ``shards`` (name order), ``extra``,
        ``deltas`` (list order). Each entry is the meta entry plus ``group`` and ``start`` (its first
        row number)."""
        m = self.meta()
        out, start = [], 0
        for g in PART_GROUPS:
            items = m.get(g) or []
            if g == "shards":
                items = sorted(items, key=lambda s: s["name"])
            for s in items:
                if self.vec_path(s["name"]).is_file() and self.ids_path(s["name"]).is_file():
                    out.append({**s, "group": g, "start": start})
                    start += int(s["n"])
        return out

    def rows_total(self) -> int:
        """Rows over every group, from ``meta.json`` (files are not opened)."""
        m = self.meta()
        return sum(int(s.get("n") or 0) for g in PART_GROUPS for s in m.get(g) or [])

    def next_part_name(self, group: str) -> str:
        pre = _GROUP_PREFIX[group]
        used = [s["name"] for s in self.meta().get(group) or []]
        k = 1 + max((int(n.rsplit("-", 1)[1]) for n in used if re.fullmatch(rf"{pre}-\d+", n)), default=0)
        return f"{pre}-{k:04d}"

    def write_part(self, group: str, name: str, ids, vecs: np.ndarray, **info) -> dict:
        """Write a ``deltas`` or ``extra`` part (the same two files as a shard), appended to its list."""
        if group not in _GROUP_PREFIX:
            raise ValueError(f"group must be one of {sorted(_GROUP_PREFIX)}, not {group!r}")
        if not _NAME_RE.match(name):
            raise ValueError(f"bad part name {name!r}")
        raw = [i.encode("ascii") if isinstance(i, str) else bytes(i) for i in ids]
        if any(len(i) > 24 or not i for i in raw):
            raise ValueError("chunk ids are 1 to 24 bytes")
        idarr = np.asarray(raw, dtype=ID_DTYPE).reshape(len(raw))
        v = np.ascontiguousarray(np.asarray(vecs, dtype=np.float16))
        m = self.meta()
        dim = int(m.get("dim") or 0)
        if v.ndim != 2 or v.shape[0] != idarr.shape[0] or (dim and v.shape[0] and v.shape[1] != dim):
            raise ValueError(f"vectors {v.shape} do not match {idarr.shape[0]} ids of width {dim}")
        vb, ib = npy_bytes(v), npy_bytes(idarr)
        _write_atomic(self.ids_path(name), ib)
        _write_atomic(self.vec_path(name), vb)
        entry = {"name": name, "n": int(idarr.shape[0]), "sha256": _sha(vb), "ids_sha256": _sha(ib), **info}
        m = self.meta()
        m[group] = [s for s in m.get(group) or [] if s["name"] != name] + [entry]
        self._write_meta(m)
        return entry

    def remove_parts(self, group: str, names) -> None:
        names = set(names)
        m = self.meta()
        m[group] = [s for s in m.get(group) or [] if s["name"] not in names]
        if not m[group]:
            m.pop(group)
        self._write_meta(m)
        for n in names:
            for p in (self.vec_path(n), self.ids_path(n)):
                p.unlink(missing_ok=True)

    def fold_deltas(self, name: str, ids, vecs: np.ndarray, delta_names) -> dict:
        """``compact``: write ``extra``/``name`` and, in one ``meta.json`` write, list it and unlist the
        given deltas; then remove the delta files."""
        raw = [i.encode("ascii") if isinstance(i, str) else bytes(i) for i in ids]
        idarr = np.asarray(raw, dtype=ID_DTYPE).reshape(len(raw))
        v = np.ascontiguousarray(np.asarray(vecs, dtype=np.float16))
        if v.ndim != 2 or v.shape[0] != idarr.shape[0]:
            raise ValueError(f"vectors {v.shape} do not match {idarr.shape[0]} ids")
        vb, ib = npy_bytes(v), npy_bytes(idarr)
        _write_atomic(self.ids_path(name), ib)
        _write_atomic(self.vec_path(name), vb)
        entry = {"name": name, "n": int(idarr.shape[0]), "sha256": _sha(vb), "ids_sha256": _sha(ib)}
        gone = set(delta_names)
        m = self.meta()
        m["extra"] = [s for s in m.get("extra") or [] if s["name"] != name] + [entry]
        m["deltas"] = [s for s in m.get("deltas") or [] if s["name"] not in gone]
        if not m["deltas"]:
            m.pop("deltas")
        self._write_meta(m)
        for n in gone:
            for p in (self.vec_path(n), self.ids_path(n)):
                p.unlink(missing_ok=True)
        return entry

    @property
    def tombstones_path(self) -> Path:
        return self.dir / "tombstones.npy"

    def tombstones(self) -> np.ndarray:
        """Sorted unique int64 row numbers that never match (re-parsed or deleted records)."""
        try:
            t = np.load(self.tombstones_path, allow_pickle=False)
        except (OSError, ValueError):
            return np.zeros(0, dtype=np.int64)
        return np.unique(np.asarray(t, dtype=np.int64).reshape(-1))

    def set_tombstones(self, rows) -> np.ndarray:
        t = np.unique(np.asarray(rows, dtype=np.int64).reshape(-1))
        if t.size:
            _write_atomic(self.tombstones_path, npy_bytes(t))
        else:
            self.tombstones_path.unlink(missing_ok=True)
        return t

    def cleanup_tmp(self) -> int:
        """Remove ``.<file>.tmp-<pid>`` files of dead processes. Returns how many."""
        if not self.dir.is_dir():
            return 0
        n = 0
        for e in os.scandir(self.dir):
            mt = _TMP_RE.match(e.name)
            if mt and e.is_file(follow_symlinks=False) and not _pid_alive(int(mt.group(1))):
                Path(e.path).unlink(missing_ok=True)
                n += 1
        return n
