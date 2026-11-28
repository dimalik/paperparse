"""Dense search over vector shards: exact shards and first-stage indexes (design §4.4, §4.5, §5.4; PKG-174).

A *vector set* is ``vectors/<name>/`` of a corpus (``corpus/vecstore.py``; ``<name>`` = the model id's
slug by default, or a derived set such as ``<slug>@256``). Rows are numbered over its parts in row
order (shards, extra, deltas). This module never imports FAISS at module level: ``faiss`` is
imported only when a first-stage index is built or opened, so exact search, ``status`` and
``verify`` work without it.

Search primitives return *candidates* (rows with float32 scores, every row within ``TIE_WINDOW`` of
the cut kept); the final order is computed once, in float64 (``_final``: pairwise NumPy sums, no
BLAS), best first with ties by row number, so the order is the same on every path, thread count and
machine.

- ``FlatShards``: exact. Each part is memory-mapped; one query is scored in blocks of ``SCAN_ROWS``
  rows on ``SCAN_THREADS`` threads (``block.astype(float32) @ q``; the cast is the cost) with BLAS
  pinned to one thread inside the scan (``threadpoolctl`` when importable; otherwise set
  ``OPENBLAS_NUM_THREADS=1`` for the query process — the float64 final order does not depend on it);
  many queries (``search_many``, the recall check's truth) in blocks of at most ``BLOCK_ROWS`` rows
  and ``BLOCK_BYTES`` of float32; ``search_rows`` scores given rows in blocks of ``GATHER_ROWS``.
- ``BinaryRescore`` (``binary``): sign bits ``np.packbits(v > 0)`` in ``codes.bin``; FAISS
  ``IndexBinaryFlat`` Hamming top ``rescore`` (1 000), then exact.
- ``IvfPqRescore`` (``ivfpq``): FAISS ``IVF{nlist},PQ{m}`` (inner product), trained on a seeded
  sample of min(1 000 000, n) rows; ``nprobe`` per query; exact rescoring of ``rescore`` (500).
- ``HnswInt8`` (``hnsw``): FAISS ``HNSW{M},SQ8`` (inner product), ``efConstruction`` 200;
  ``efSearch`` per query (FAISS 1.16 does not raise it to ``k``: it is used as given and echoed, and
  the candidates FAISS actually returned are counted); exact rescoring of ``rescore`` = max(200, 4 × limit).
- First stages run one query on one FAISS thread (``QUERY_THREADS``; the recall check measures the same).
  Opening a build checks its file sizes against ``meta.json: files`` and the index's ``ntotal`` /
  width against ``meta.json: n`` / ``dim``; a damaged build is never used.

Every first stage is followed by exact rescoring from the float16 shards, so returned scores are
exact cosines whatever ran. Rows not covered by the index (the delta) are searched exactly and
merged; tombstoned rows and rows whose record is unknown never match.

``RowMap`` (``vectors/<name>/rowmap.npz``, written deterministically): per row the chunk id, kind,
paper and the first 8 bytes of the record's ``text_sha256`` *as embedded*; the parts it was built
from (``fingerprint``). Shard rows come from the chunk-stage shards of an index directory (else from
``corpus.sqlite``, which must not have changed since the shards were written); delta and extra rows
from the ``<part>.rows.npy`` file written with each part. Rebuilt from the parts when they change.

``open_index(corpus, model_id, prefer=None)`` → ``DenseIndex`` (or None: no vector set). Preference
(``prefer`` / ``params.first_stage`` = ``auto``): ``release.json: defaults.first_stage``, else
``default`` of ``ann/<name>/meta.json``, else ``flat`` when the set has ≤ ``EXACT_MAX_ROWS`` rows,
else none (``NO_FIRST_STAGE``). A recorded ``flat`` default on a set that has grown past
``EXACT_MAX_ROWS`` (deltas) stays exact with a note naming ``run ann``. A first stage that cannot be
used (FAISS not importable, not built, damaged, out of date with the vectors) falls back to exact
shards with a note when the set is small enough, else to none. An explicitly requested first stage,
build key (``ann_key``, also with ``auto``) or vector set that does not exist is refused
(``DenseRefused``), never replaced.

Restrictions (``dense_search``), evaluated before "no first stage" makes dense unavailable:
``paper_id`` → exact over that paper's rows (empty when ``filters`` exclude the paper); ``kinds`` →
a row mask (FAISS ``IDSelectorBitmap`` on every first stage); a mask or filter leaving ≤
``SMALL_EXACT_ROWS`` rows → exact over those rows; ``filters`` (year, categories) → over-fetch ×
``OVERFETCH`` (``rescore`` × 4 too), keep matching papers, and exact over the filtered rows when
fewer than ``limit`` survive and they are ≤ ``FILTER_EXACT_MAX_ROWS``; otherwise the survivors are
returned with ``filter_short: true``. Rows whose record text changed since they were embedded
(stale) and second copies of a chunk id are skipped *before* the cut: the search is repeated deeper
until ``limit`` valid rows are found or the candidates run out, and a note says how many were skipped.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import time
import zipfile
from pathlib import Path

import numpy as np

from .store import DenseRefused
from .vecstore import ID_DTYPE, ROWS_DTYPE, PartMissing, VecStore

__all__ = ["TYPES", "FIRST_STAGES", "EXACT_MAX_ROWS", "FILTER_EXACT_MAX_ROWS", "SMALL_EXACT_ROWS", "BLOCK_ROWS",
           "OVERFETCH", "NO_FIRST_STAGE", "RowMap", "ShardSet", "FlatShards", "BinaryRescore", "IvfPqRescore",
           "HnswInt8", "NoIndex", "DenseIndex", "open_index", "dense_search", "build_rowmap", "load_rowmap",
           "build_first_stage", "add_rows", "build_key", "default_build_params", "resolve_nlist", "default_pq_m",
           "faiss_available", "vector_set_name", "ann_dir", "fingerprint", "clear_cache", "DEFAULT_RESCORE",
           "DEFAULT_EF_SEARCH", "DEFAULT_NPROBE", "rescore_for", "ANN_META", "write_json", "delta_plan",
           "append_delta", "iter_chunk_info_from_shards", "chunk_shard_paths", "record_sources", "check_build_files",
           "rows_for_records", "open_stage", "TIE_WINDOW"]

TYPES = ("hnsw", "binary", "ivfpq")
FIRST_STAGES = ("auto", "flat") + TYPES
EXACT_MAX_ROWS = 2_000_000          # a set of at most this many rows needs no first stage (exact shards)
FILTER_EXACT_MAX_ROWS = 500_000     # filtered rows searched exactly when the over-fetch is short
SMALL_EXACT_ROWS = 20_000           # a mask / filter leaving at most this many rows: exact over them directly
BLOCK_ROWS = 262_144                # rows per block of the many-query exact scan …
BLOCK_BYTES = 256 << 20             # … and at most this much float32 per block
GATHER_ROWS = 65_536                # rows gathered at a time when scoring given rows
OVERFETCH = 4
MAX_FETCH = 32_000                  # deepest refill of one search (stale / duplicate rows skipped)
TIE_WINDOW = 1e-5                   # candidates within this of the cut are kept for the float64 order
NO_FIRST_STAGE = "no first-stage index"
UNKNOWN_KIND = 255
DEFAULT_RESCORE = {"binary": 1000, "ivfpq": 500}   # hnsw: max(200, 4 × limit)
HNSW_RESCORE_MIN = 200
DEFAULT_EF_SEARCH = 256             # when the recall check has not tuned it
DEFAULT_NPROBE = 64
DEFAULT_HNSW = {"M": 32, "efConstruction": 200}
TRAIN_MAX = 1_000_000
NLIST_LARGE = 16_384
NLIST_LARGE_FROM = 2_000_000        # rows from which IVF uses NLIST_LARGE lists
ANN_META = "meta.json"
INDEX_FILE = {"hnsw": "index.faiss", "ivfpq": "index.faiss", "binary": "codes.bin"}
DEFAULT_KINDS5 = frozenset(("paper", "passage", "table", "equation", "figure"))
_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.=-]{0,63}$")
_SET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.=@+~-]{0,127}$")  # <slug>[~form][+variant][@dims][.i8]
_ZIP_TIME = (1980, 1, 1, 0, 0, 0)


# --- small helpers -------------------------------------------------------------------------------

def vector_set_name(model_id: str) -> str:
    """The default vector set of a model: its slug (``corpus.vectors.slug``)."""
    return model_id.replace("/", "--").replace(":", "_")


def ann_dir(corpus: Path, vset: str) -> Path:
    return Path(corpus) / "ann" / vset


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path: Path, obj) -> None:
    _atomic_bytes(Path(path), (json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode())


def _read_json(path: Path) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def fingerprint(parts: list[dict]) -> list[list]:
    """What identifies the rows of a vector set: ``[group, name, n, sha256, ids_sha256]`` per part."""
    return [[p["group"], p["name"], int(p["n"]), p.get("sha256"), p.get("ids_sha256")] for p in parts]


def faiss_available() -> bool:
    """FAISS can be found (``find_spec``: nothing is imported)."""
    import importlib.util
    try:
        return importlib.util.find_spec("faiss") is not None
    except (ImportError, ValueError):
        return False


def _faiss():
    import faiss
    return faiss


QUERY_THREADS = 1  # one query at a time: FAISS's OpenMP fan-out costs ~35 ms per query (binary, 1.16), and the
#                    recall check measures single-thread latency, so query time matches what was measured


class _threads:
    def __init__(self, n: int):
        self.n, self.old = n, None

    def __enter__(self):
        f = _faiss()
        self.old = f.omp_get_max_threads()
        if self.old != self.n:
            f.omp_set_num_threads(self.n)

    def __exit__(self, *exc):
        if self.old is not None and self.old != self.n:
            _faiss().omp_set_num_threads(self.old)


def _blas_one():
    """BLAS on one thread while our own threads scan (``threadpoolctl`` when importable)."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return contextlib.nullcontext()
    return threadpool_limits(limits=1, user_api="blas")


def rescore_for(kind: str, limit: int) -> int:
    if kind == "hnsw":
        return max(HNSW_RESCORE_MIN, 4 * limit)
    return DEFAULT_RESCORE.get(kind, limit)


def _sha8(hexes) -> np.ndarray:
    out = np.zeros(len(hexes), dtype=np.uint64)
    for i, h in enumerate(hexes):
        if h:
            out[i] = int(h[:16], 16)
    return out


def _encode_ids(ids) -> np.ndarray:
    return np.asarray([i.encode("ascii") if isinstance(i, str) else bytes(i) for i in ids], dtype=ID_DTYPE)


def _open_vectors(path: Path):
    """A part's vectors as a read-only memory map (tests wrap it to count rows read)."""
    return np.load(path, mmap_mode="r", allow_pickle=False)


def rows_for_records(records: list[dict]) -> np.ndarray:
    """``ROWS_DTYPE`` facts (8-byte text hash, kind, paper) of records as they are embedded now."""
    r = np.zeros(len(records), dtype=ROWS_DTYPE)
    for x in records:
        for f, w in (("kind", 16), ("paper_id", 64)):
            if len(str(x.get(f) or "").encode()) > w:
                raise ValueError(f"record {x.get('chunk_id')}: {f} {x.get(f)!r} is longer than {w} bytes")
    if records:
        r["sha8"] = _sha8([x.get("text_sha256") or "" for x in records])
        r["kind"] = [str(x.get("kind") or "").encode() for x in records]
        r["paper"] = [str(x.get("paper_id") or "").encode() for x in records]
    return r


# --- RowMap --------------------------------------------------------------------------------------

class RowMap:
    """Row ↔ chunk id, kind and paper of every row of a vector set."""

    def __init__(self, ids: np.ndarray, kind: np.ndarray, paper: np.ndarray, sha8: np.ndarray, kinds: list[str],
                 papers: list[str], fp: list):
        self.ids, self.kind, self.paper, self.sha8 = ids, kind, paper, sha8
        self.kinds, self.papers, self.fingerprint = list(kinds), list(papers), fp
        self._pidx: dict | None = None
        self._porder = None
        self._pstart = None

    @property
    def n(self) -> int:
        return int(self.ids.shape[0])

    def chunk_id(self, row: int) -> str:
        return self.ids[row].decode("ascii")

    def known(self) -> np.ndarray:
        return self.kind != UNKNOWN_KIND

    def kind_mask(self, kinds) -> np.ndarray | None:
        """Rows of these kinds (None: every known row qualifies)."""
        want = {k for k in kinds}
        present = set(self.kinds)
        if present <= want:
            return None
        codes = [i for i, k in enumerate(self.kinds) if k in want]
        return np.isin(self.kind, np.asarray(codes, dtype=np.uint8))

    def paper_index(self) -> dict:
        if self._pidx is None:
            self._pidx = {p: i for i, p in enumerate(self.papers)}
        return self._pidx

    def paper_rows(self, paper_id: str) -> np.ndarray:
        code = self.paper_index().get(paper_id)
        if code is None:
            return np.zeros(0, dtype=np.int64)
        if self._porder is None:
            self._porder = np.argsort(self.paper, kind="stable")
            self._pstart = np.searchsorted(self.paper[self._porder], np.arange(len(self.papers) + 1))
        return self._porder[self._pstart[code]:self._pstart[code + 1]].astype(np.int64)

    def paper_mask(self, paper_ids) -> np.ndarray:
        lut = np.zeros(len(self.papers) + 1, dtype=bool)  # the last entry answers paper -1 (unknown)
        idx = self.paper_index()
        for p in paper_ids:
            c = idx.get(p)
            if c is not None:
                lut[c] = True
        return lut[self.paper]

    def text_digest(self) -> str:
        """Content digest of the row map's ids and text hashes (recall-check signature)."""
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.ids).tobytes())
        h.update(np.ascontiguousarray(self.sha8).tobytes())
        return h.hexdigest()

    # --- files ------------------------------------------------------------------------------

    def to_bytes(self) -> bytes:
        arrays = {"ids": self.ids, "kind": self.kind, "paper": self.paper, "sha8": self.sha8,
                  "kinds": np.asarray(self.kinds, dtype="U32"), "papers": np.asarray(self.papers, dtype="U64"),
                  "fingerprint": np.frombuffer(json.dumps(self.fingerprint).encode(), dtype=np.uint8)}
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:  # fixed times: equal rows give equal bytes
            for name in sorted(arrays):
                b = io.BytesIO()
                np.save(b, np.ascontiguousarray(arrays[name]), allow_pickle=False)
                z.writestr(zipfile.ZipInfo(f"{name}.npy", date_time=_ZIP_TIME), b.getvalue())
        return buf.getvalue()

    def save(self, path: Path) -> bool:
        try:
            _atomic_bytes(Path(path), self.to_bytes())
        except OSError:
            return False  # a read-only release: the map stays in memory
        return True

    @classmethod
    def load(cls, path: Path) -> "RowMap | None":
        try:
            with np.load(path, allow_pickle=False) as z:
                return cls(z["ids"], z["kind"], z["paper"], z["sha8"], [str(k) for k in z["kinds"].tolist()],
                           [str(p) for p in z["papers"].tolist()], json.loads(bytes(z["fingerprint"]).decode()))
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            return None

    def take(self, rows: np.ndarray, fp: list) -> "RowMap":
        """The map of these rows (in this order): kinds kept, papers renumbered by first row."""
        rows = np.asarray(rows, dtype=np.int64)
        paper = self.paper[rows]
        known = paper >= 0
        n = int(rows.shape[0])
        first = np.full(len(self.papers), n, dtype=np.int64)
        np.minimum.at(first, paper[known], np.nonzero(known)[0])
        used = np.nonzero(first < n)[0]
        used = used[np.argsort(first[used], kind="stable")]
        new_code = np.full(len(self.papers), -1, dtype=np.int32)
        new_code[used] = np.arange(used.size, dtype=np.int32)
        return RowMap(self.ids[rows], self.kind[rows], np.where(known, new_code[np.maximum(paper, 0)], -1).astype(np.int32),
                      self.sha8[rows], self.kinds, [self.papers[c] for c in used], fp)

    def appended(self, other: "RowMap", fp: list) -> "RowMap":
        """This map followed by ``other`` (rows of new parts)."""
        kinds_sorted = sorted(set(self.kinds) | set(other.kinds))
        remap_self = np.full(256, UNKNOWN_KIND, dtype=np.uint8)
        for i, k in enumerate(self.kinds):
            remap_self[i] = kinds_sorted.index(k)
        remap_other = np.full(256, UNKNOWN_KIND, dtype=np.uint8)
        for i, k in enumerate(other.kinds):
            remap_other[i] = kinds_sorted.index(k)
        papers = list(self.papers)
        pidx = dict(self.paper_index())
        omap = np.full(len(other.papers) + 1, -1, dtype=np.int32)
        for i, p in enumerate(other.papers):
            if p not in pidx:
                pidx[p] = len(papers)
                papers.append(p)
            omap[i] = pidx[p]
        return RowMap(np.concatenate([self.ids, other.ids]),
                      np.concatenate([remap_self[self.kind], remap_other[other.kind]]),
                      np.concatenate([self.paper, omap[other.paper]]).astype(np.int32),
                      np.concatenate([self.sha8, other.sha8]), kinds_sorted, papers, fp)


def _code(values: list[str]) -> tuple[np.ndarray, list[str]]:
    """Codes by first appearance (row order) and the names in that order."""
    names: dict[str, int] = {}
    codes = np.asarray([names.setdefault(v, len(names)) for v in values], dtype=np.int64)
    return codes, list(names)


def build_rowmap(ids: np.ndarray, info_batches, fp: list) -> RowMap:
    """``ids``: the chunk ids in row order; ``info_batches``: an iterable of ``(chunk_ids, paper_ids,
    kinds, text_sha256s)`` lists covering (at least) those records, in any order. Rows whose record
    is not found get the unknown kind (they never match). Kinds are coded in name order and papers in
    order of their first row, so equal rows give equal maps whatever the source."""
    n = int(ids.shape[0])
    order = np.argsort(ids, kind="stable")
    sids = ids[order]
    kind_s = np.full(n, "", dtype=object)
    paper_s = np.full(n, "", dtype=object)
    sha8 = np.zeros(n, dtype=np.uint64)
    for cids, pids, knds, shas in info_batches:
        if not len(cids):
            continue
        b = _encode_ids(cids)
        lo = np.searchsorted(sids, b, "left")
        hi = np.searchsorted(sids, b, "right")
        hit = np.nonzero(hi > lo)[0]
        if not hit.size:
            continue
        s8 = _sha8([shas[i] for i in hit])
        for j, i in enumerate(hit):
            rows = order[lo[i]:hi[i]]
            kind_s[rows] = knds[i]
            paper_s[rows] = pids[i]
            sha8[rows] = s8[j]
    return _rowmap_from(ids, list(kind_s), list(paper_s), sha8, fp)


def _rowmap_from(ids: np.ndarray, kinds: list, papers: list, sha8: np.ndarray, fp: list) -> RowMap:
    """Kinds coded in name order (empty = unknown); papers by first row (empty = none)."""
    names = sorted({k for k in kinds if k})
    if len(names) >= UNKNOWN_KIND:
        raise ValueError("too many record kinds for the row map")
    kc = {k: i for i, k in enumerate(names)}
    kind = np.asarray([kc[k] if k else UNKNOWN_KIND for k in kinds], dtype=np.uint8).reshape(-1)
    pnames: dict[str, int] = {}
    paper = np.asarray([pnames.setdefault(p, len(pnames)) if (p and k) else -1 for p, k in zip(papers, kinds)],
                       dtype=np.int32).reshape(-1)
    return RowMap(ids, kind, paper, np.asarray(sha8, dtype=np.uint64).reshape(-1), names, list(pnames), fp)


def _part_ids(vs: VecStore, parts: list[dict]) -> np.ndarray:
    arrs = [np.load(vs.ids_path(p["name"]), allow_pickle=False) for p in parts]
    return np.concatenate(arrs).astype(ID_DTYPE) if arrs else np.zeros(0, dtype=ID_DTYPE)


def _rowmap_of_parts(vs: VecStore, parts: list[dict]) -> RowMap:
    """The rows of delta / extra parts from the facts written with them."""
    ids = _part_ids(vs, parts)
    rows = [vs.part_rows(p["name"]) for p in parts]
    r = np.concatenate(rows) if rows else np.zeros(0, dtype=ROWS_DTYPE)
    if r.shape[0] != ids.shape[0]:
        raise PartMissing(f"{vs.dir}: rows files do not match the ids of {[p['name'] for p in parts]}")
    return _rowmap_from(ids, [k.decode() for k in r["kind"].tolist()], [p.decode() for p in r["paper"].tolist()],
                        r["sha8"], fingerprint(parts))


def iter_chunk_info_from_shards(paths):
    """``(chunk_ids, paper_ids, kinds, text_sha256s)`` per chunk-stage shard (``chunks/shard-NNNN.jsonl.gz``)."""
    import gzip
    for p in paths:
        cids, pids, kinds, shas = [], [], [], []
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                for c in json.loads(line).get("chunks") or []:
                    cids.append(c["chunk_id"])
                    pids.append(c.get("paper_id") or "")
                    kinds.append(c.get("kind") or "")
                    shas.append(c.get("text_sha256") or "")
        yield cids, pids, kinds, shas


def chunk_shard_paths(corpus: Path, variant: str | None = None) -> list[Path] | None:
    """The chunk-stage shards of an index directory (``state/chunk[.<variant>].json``), or None."""
    corpus = Path(corpus)
    man = _read_json(corpus / "state" / (f"chunk.{variant}.json" if variant else "chunk.json"))
    names = sorted(k for k, v in (man.get("shards") or {}).items() if (v or {}).get("status") == "done")
    if not names:
        return None
    cdir = corpus / (f"chunks.{variant}" if variant else "chunks")
    paths = [cdir / f"{n}.jsonl.gz" for n in names]
    return paths if all(p.is_file() for p in paths) else None


def load_rowmap(vs: VecStore, info_source=None, *, base_source=None, save: bool = True) -> RowMap:
    """The set's row map: ``rowmap.npz`` when it matches the parts, else built from the parts. Shard
    rows read ``base_source()`` (the chunk-stage shards the vectors were made from) when given, else
    ``info_source()`` (the current records, e.g. ``SqliteStore.iter_chunk_info`` — right only as long as
    they have not changed since the shards were written); delta / extra rows read their own
    ``<part>.rows.npy``. A map whose shard rows already match is extended, never re-read."""
    parts = vs.parts()
    fp = fingerprint(parts)
    path = vs.dir / "rowmap.npz"
    rm = RowMap.load(path) if path.is_file() else None
    if rm is not None and rm.fingerprint == fp:
        return rm
    base = [p for p in parts if p["group"] == "shards"]
    rest = parts[len(base):]
    nb = len(base)
    if rm is not None and rm.fingerprint[:nb] == fingerprint(base) and len(rm.fingerprint) >= nb:
        head = rm.take(np.arange(sum(int(p["n"]) for p in base)), fingerprint(base))
    else:
        src = base_source or info_source
        if src is None and base:
            raise DenseRefused(f"{path} does not match the vector set's shards and no record source was given")
        head = build_rowmap(_part_ids(vs, base), src() if base else [], fingerprint(base))
    rm = head.appended(_rowmap_of_parts(vs, rest), fp) if rest else RowMap(
        head.ids, head.kind, head.paper, head.sha8, head.kinds, head.papers, fp)
    if save:
        rm.save(path)
    return rm


def record_sources(corpus: Path, vs: VecStore, store=None) -> dict:
    """``{"base_source", "info_source"}`` for ``load_rowmap``: the chunk-stage shards of an index
    directory, else the store's current records."""
    paths = chunk_shard_paths(corpus, vs.meta().get("variant"))
    info = (lambda: store.iter_chunk_info()) if store is not None and hasattr(store, "iter_chunk_info") else None
    return {"base_source": (lambda: iter_chunk_info_from_shards(paths)) if paths else None, "info_source": info}


# --- shards and exact search ---------------------------------------------------------------------

class ShardSet:
    """The parts of one vector set, memory-mapped on first use."""

    def __init__(self, vs: VecStore, parts: list[dict] | None = None):
        self.vs = vs
        self.parts = vs.parts() if parts is None else parts
        self.starts = np.asarray([p["start"] for p in self.parts] + [sum(int(p["n"]) for p in self.parts)],
                                 dtype=np.int64)
        self.n = int(self.starts[-1])
        self.dim = int(vs.meta().get("dim") or 0)
        self._mm: dict[int, object] = {}
        self.rows_read = 0  # rows gathered for rescoring (information; tests count through _open_vectors)

    def mm(self, i: int):
        if i not in self._mm:
            m = _open_vectors(self.vs.vec_path(self.parts[i]["name"]))
            if len(m.shape) != 2 or m.shape[0] != int(self.parts[i]["n"]):
                raise PartMissing(f"{self.parts[i]['name']}: {tuple(m.shape)} does not match its meta entry")
            if not self.dim:
                self.dim = int(m.shape[1])
            self._mm[i] = m
        return self._mm[i]

    def open_all(self) -> None:
        for i in range(len(self.parts)):
            self.mm(i)

    def _f32(self, a) -> np.ndarray:
        x = np.asarray(a, dtype=np.float32)
        if a.dtype != np.float16:  # a derived set (e.g. int8): cosine needs unit rows
            x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        return x

    def block_rows(self, extra_cols: int = 1) -> int:
        d = max(1, self.dim)
        return int(max(1024, min(BLOCK_ROWS, BLOCK_BYTES // (4 * d * max(1, extra_cols)))))

    def blocks(self, lo: int = 0, hi: int | None = None, rows: int | None = None):
        """``(first row, float32 block)`` over rows ``[lo, hi)``."""
        hi = self.n if hi is None else hi
        rows = rows or self.block_rows()
        for i, p in enumerate(self.parts):
            a, b = int(self.starts[i]), int(self.starts[i + 1])
            s, e = max(a, lo), min(b, hi)
            if s >= e:
                continue
            m = self.mm(i)
            for x in range(s, e, rows):
                y = min(x + rows, e)
                yield x, self._f32(m[x - a:y - a])

    def gather(self, rows: np.ndarray) -> np.ndarray:
        """float32 rows (in the given order) read through the memory maps."""
        rows = np.asarray(rows, dtype=np.int64)
        out = np.empty((rows.shape[0], max(1, self.dim)), dtype=np.float32)
        if not rows.size:
            return out[:, :self.dim] if self.dim else out
        part = np.searchsorted(self.starts, rows, "right") - 1
        for i in np.unique(part):
            sel = np.nonzero(part == i)[0]
            local = rows[sel] - self.starts[i]
            o = np.argsort(local, kind="stable")
            got = self._f32(self.mm(int(i))[local[o]])
            out[sel[o]] = got
        self.rows_read += int(rows.shape[0])
        return out

    def score_rows(self, q: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """float32 scores of given rows, gathered ``GATHER_ROWS`` at a time."""
        rows = np.asarray(rows, dtype=np.int64)
        out = np.empty(rows.shape[0], dtype=np.float32)
        for a in range(0, rows.shape[0], GATHER_ROWS):
            out[a:a + GATHER_ROWS] = self.gather(rows[a:a + GATHER_ROWS]) @ q
        return out

    def score64(self, q: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """float64 scores (pairwise NumPy sums; no BLAS): the same bits on every machine and thread count."""
        if not len(rows):
            return np.zeros(0, dtype=np.float64)
        x = self.gather(rows).astype(np.float64)
        return (x * np.asarray(q, dtype=np.float64)[None, :]).sum(axis=1)


SCAN_ROWS = 8192                    # rows per task of the threaded exact scan of one query
SCAN_THREADS = max(1, min(8, os.cpu_count() or 1))
_POOL = None


def _pool():
    """Threads for the exact scan: NumPy releases the GIL in the float16 → float32 cast (the cost)
    and in BLAS (pinned to one thread meanwhile); per-block candidates are merged and ordered in
    float64, so the result does not depend on the thread count."""
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(SCAN_THREADS, thread_name_prefix="flat-scan")
    return _POOL


def _cands(rows: np.ndarray, scores: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``limit`` best float32 scores *and every row within ``TIE_WINDOW`` of the cut* (a superset
    the float64 final order chooses from); -inf dropped."""
    ok = np.isfinite(scores)
    rows, scores = rows[ok], scores[ok]
    if rows.size > limit:
        kth = -np.partition(-scores, limit - 1)[limit - 1]
        keep = scores >= kth - TIE_WINDOW
        rows, scores = rows[keep], scores[keep]
    return rows, scores


def _final(shards: ShardSet, q: np.ndarray, rows: np.ndarray, limit: int) -> list[tuple[int, float]]:
    """Best first by the float64 cosine, ties by row; at most ``limit``."""
    rows = np.unique(np.asarray(rows, dtype=np.int64))
    if not rows.size:
        return []
    s = shards.score64(q, rows)
    o = np.lexsort((rows, -s))[:limit]
    return list(zip(rows[o].tolist(), s[o].tolist()))


class FlatShards:
    """Exact cosine over every row (the ground truth)."""

    kind = "flat"
    key = None
    meta: dict = {}

    def __init__(self, shards: ShardSet):
        self.shards = shards
        self.covered = shards.n
        self.last_candidates = None

    def effective(self, limit: int, params: dict | None) -> dict:
        return {}

    def candidates(self, qvec, limit: int, *, row_mask=None, lo: int = 0, hi: int | None = None):
        q = np.asarray(qvec, dtype=np.float32)
        hi = self.shards.n if hi is None else hi
        spans = []  # (first row, part, local start, local end): blocks of SCAN_ROWS, cast + scored on threads
        for i, p in enumerate(self.shards.parts):
            a, b = int(self.shards.starts[i]), int(self.shards.starts[i + 1])
            for x in range(max(a, lo), min(b, hi), SCAN_ROWS):
                y = min(x + SCAN_ROWS, b, hi)
                if row_mask is None or row_mask[x:y].any():
                    spans.append((x, i, x - a, y - a))

        def one(span):
            x, i, a, b = span
            s = self.shards._f32(self.shards.mm(i)[a:b]) @ q
            if row_mask is not None:
                s = np.where(row_mask[x:x + s.shape[0]], s, -np.inf).astype(np.float32)
            return _cands(np.arange(x, x + s.shape[0], dtype=np.int64), s, limit)

        for i in {sp[1] for sp in spans}:
            self.shards.mm(i)  # open the maps on this thread
        with _blas_one():
            got = list(_pool().map(one, spans)) if len(spans) > 1 else [one(sp) for sp in spans]
        if not got:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        return _cands(np.concatenate([g[0] for g in got]), np.concatenate([g[1] for g in got]), limit)

    def search(self, qvec, limit: int, *, row_mask=None, params=None, lo: int = 0, hi: int | None = None,
               eff=None):
        r, _ = self.candidates(qvec, limit, row_mask=row_mask, lo=lo, hi=hi)
        return _final(self.shards, np.asarray(qvec, dtype=np.float32), r, limit)

    def row_candidates(self, qvec, rows, limit: int):
        rows = np.unique(np.asarray(rows, dtype=np.int64))
        return _cands(rows, self.shards.score_rows(np.asarray(qvec, dtype=np.float32), rows), limit)

    def search_rows(self, qvec, rows, limit: int):
        r, _ = self.row_candidates(qvec, rows, limit)
        return _final(self.shards, np.asarray(qvec, dtype=np.float32), r, limit)

    def search_many(self, Q: np.ndarray, limit: int, *, exclude=None, row_mask=None):
        """Per query the exact ``[(row, cosine)]`` best first (float64 order, ties by row): boundary
        ties are kept through every block. ``exclude[i]``: a row query ``i`` must not return (its own
        row), -1 for none."""
        Q = np.ascontiguousarray(np.asarray(Q, dtype=np.float32))
        nq = Q.shape[0]
        ex = np.full(nq, -1, dtype=np.int64) if exclude is None else np.asarray(exclude, dtype=np.int64)
        best_r = [np.zeros(0, np.int64) for _ in range(nq)]
        best_s = [np.zeros(0, np.float32) for _ in range(nq)]
        for start, blk in self.shards.blocks(rows=self.shards.block_rows(extra_cols=max(1, nq // 64))):
            S = Q @ blk.T  # [nq, B]
            b = blk.shape[0]
            if row_mask is not None:
                S[:, ~row_mask[start:start + b]] = -np.inf
            inb = (ex >= start) & (ex < start + b)
            S[np.nonzero(inb)[0], ex[inb] - start] = -np.inf
            k = min(limit, b)
            kth = -np.partition(-S, k - 1, axis=1)[:, k - 1]
            for i in range(nq):
                idx = np.nonzero(S[i] >= kth[i] - TIE_WINDOW)[0]
                best_r[i], best_s[i] = _cands(np.concatenate([best_r[i], idx + start]),
                                              np.concatenate([best_s[i], S[i, idx]]), limit)
        return [_final(self.shards, Q[i], best_r[i], limit) for i in range(nq)]


# --- first stages ---------------------------------------------------------------------------------

def _bitmap_selector(mask: np.ndarray, n: int):
    faiss = _faiss()
    bits = np.packbits(np.asarray(mask[:n], dtype=bool), bitorder="little")
    sel = faiss.IDSelectorBitmap(n, faiss.swig_ptr(bits))
    return sel, bits  # the caller keeps ``bits`` alive while searching


def check_build_files(d: Path, meta: dict) -> str | None:
    """Why a build directory cannot be used (missing file, size other than ``meta.json: files``), or None."""
    files = meta.get("files") or {}
    if not files or int(meta.get("n", -1)) < 0:
        return "meta.json lists no files"
    for name, info in files.items():
        p = Path(d) / name
        if not p.is_file():
            return f"{name} is missing"
        if int(info.get("bytes", -1)) != p.stat().st_size:
            return f"{name} has {p.stat().st_size} bytes, meta.json says {info.get('bytes')}"
    return None


class _FirstStage:
    kind = ""

    def __init__(self, d: Path, shards: ShardSet, meta: dict):
        self.dir, self.shards, self.meta = d, shards, meta
        self.key = meta.get("key")
        self.covered = int(meta["n"])
        self.last_candidates = None  # valid ids the last FAISS search returned (before rescoring)
        why = check_build_files(d, meta)
        if why:
            raise DenseRefused(f"first stage {self.kind}/{self.key} is damaged: {why}")

    def _read(self, faiss, f: Path):
        try:
            return faiss.read_index(str(f), faiss.IO_FLAG_MMAP)
        except RuntimeError as e:  # FAISS validates what it reads (e.g. HNSW neighbour ids)
            raise DenseRefused(f"first stage {self.kind}/{self.key} is damaged: {str(e)[:200]}")

    def _check_index(self, index) -> None:
        if int(index.ntotal) != self.covered or int(index.d) != int(self.meta["dim"]):
            raise DenseRefused(f"first stage {self.kind}/{self.key} is damaged: ntotal {index.ntotal} / width "
                               f"{index.d}, meta.json says {self.covered} / {self.meta['dim']}")

    def effective(self, limit: int, params: dict | None) -> dict:
        p = params or {}
        resc = p.get("rescore") or self.meta.get("tuned", {}).get("rescore") or rescore_for(self.kind, limit)
        return {"rescore": int(max(int(resc), limit))}

    def raw_candidates(self, q: np.ndarray, k: int, sel, eff: dict) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def candidates(self, qvec, limit: int, *, row_mask=None, params=None, eff: dict | None = None):
        q = np.asarray(qvec, dtype=np.float32)
        eff = eff or self.effective(limit, params)
        sel = None
        if row_mask is not None:  # the masks of DenseIndex are cached per kinds: so is their selector
            c = getattr(self, "_sel", None)
            if c is None or c[0] is not row_mask:
                self._sel = c = (row_mask, *_bitmap_selector(row_mask, self.covered))
            sel = c[1]
        with _threads(QUERY_THREADS):
            rows = self.raw_candidates(q, int(eff["rescore"]), sel, eff)
        rows = rows[(rows >= 0) & (rows < self.covered)]
        self.last_candidates = int(rows.size)
        if row_mask is not None and rows.size:
            rows = rows[row_mask[rows]]
        rows = np.unique(rows)
        return _cands(rows, self.shards.score_rows(q, rows), limit)

    def search(self, qvec, limit: int, *, row_mask=None, params=None, eff: dict | None = None):
        r, _ = self.candidates(qvec, limit, row_mask=row_mask, params=params, eff=eff)
        return _final(self.shards, np.asarray(qvec, dtype=np.float32), r, limit)


class BinaryRescore(_FirstStage):
    kind = "binary"

    def __init__(self, d, shards, meta):
        super().__init__(d, shards, meta)
        faiss = _faiss()
        dim = int(meta["dim"])
        codes = np.fromfile(d / INDEX_FILE["binary"], dtype=np.uint8)
        nb = (dim + 7) // 8
        if codes.size != self.covered * nb:
            raise DenseRefused(f"first stage binary/{self.key} is damaged: codes.bin holds {codes.size} bytes, "
                               f"not {self.covered} × {nb}")
        self.index = faiss.IndexBinaryFlat(nb * 8)
        if self.covered:
            self.index.add(codes.reshape(self.covered, nb))

    def raw_candidates(self, q, k, sel, eff):
        faiss = _faiss()
        code = np.packbits(q > 0)[None, :]
        if sel is not None:
            sp = faiss.SearchParameters()
            sp.sel = sel
            _, idx = self.index.search(code, k, params=sp)
        else:
            _, idx = self.index.search(code, k)
        return idx[0].astype(np.int64)


class IvfPqRescore(_FirstStage):
    kind = "ivfpq"

    def __init__(self, d, shards, meta):
        super().__init__(d, shards, meta)
        faiss = _faiss()
        self.index = self._read(faiss, d / INDEX_FILE["ivfpq"])
        self._check_index(self.index)

    def effective(self, limit, params):
        e = super().effective(limit, params)
        p = params or {}
        e["nprobe"] = int(p.get("nprobe") or self.meta.get("tuned", {}).get("nprobe") or DEFAULT_NPROBE)
        return e

    def raw_candidates(self, q, k, sel, eff):
        faiss = _faiss()
        sp = faiss.SearchParametersIVF()
        sp.nprobe = int(eff["nprobe"])
        if sel is not None:
            sp.sel = sel
        _, idx = self.index.search(q[None, :], k, params=sp)
        return idx[0].astype(np.int64)


class HnswInt8(_FirstStage):
    kind = "hnsw"

    def __init__(self, d, shards, meta):
        super().__init__(d, shards, meta)
        faiss = _faiss()
        self.index = self._read(faiss, d / INDEX_FILE["hnsw"])
        self._check_index(self.index)

    def effective(self, limit, params):
        e = super().effective(limit, params)
        p = params or {}
        e["ef_search"] = int(p.get("ef_search") or self.meta.get("tuned", {}).get("ef_search") or DEFAULT_EF_SEARCH)
        return e

    def raw_candidates(self, q, k, sel, eff):
        faiss = _faiss()
        sp = faiss.SearchParametersHNSW()
        sp.efSearch = int(eff["ef_search"])
        if sel is not None:
            sp.sel = sel
        _, idx = self.index.search(q[None, :], k, params=sp)
        return idx[0].astype(np.int64)


class NoIndex:
    """No usable first stage on a set above ``EXACT_MAX_ROWS`` rows: only restricted searches (a paper,
    a small mask or filter) run, exactly; anything else is unavailable."""

    kind = "none"
    key = None
    covered = 0
    meta: dict = {}
    last_candidates = None

    def effective(self, limit, params):
        return {}


_CLASSES = {"hnsw": HnswInt8, "binary": BinaryRescore, "ivfpq": IvfPqRescore}


def open_stage(kind: str, d: Path, shards: ShardSet, meta: dict):
    return _CLASSES[kind](d, shards, meta)


# --- building ------------------------------------------------------------------------------------

def default_pq_m(dim: int) -> int:
    """128 sub-quantizers when the width allows (1024 → 8 dims each), else the largest divisor of
    the width that is at most width / 2."""
    if dim % 128 == 0 and dim >= 256:
        return 128
    for m in range(max(1, dim // 2), 0, -1):
        if dim % m == 0:
            return m
    return 1


def resolve_nlist(n: int) -> int:
    """16 384 when n ≥ 2 M, else max(256, 4·√n) rounded to the nearest power of two."""
    if n >= NLIST_LARGE_FROM:
        return NLIST_LARGE
    x = max(256.0, 4.0 * float(n) ** 0.5)
    return int(2 ** round(np.log2(x)))


def default_build_params(kind: str, n: int, dim: int) -> dict:
    if kind == "hnsw":
        return dict(DEFAULT_HNSW)
    if kind == "ivfpq":
        return {"nlist": resolve_nlist(n), "m": default_pq_m(dim)}
    return {}


def build_key(kind: str, params: dict) -> str:
    if kind == "hnsw":
        return f"M{int(params['M'])}-efc{int(params['efConstruction'])}"
    if kind == "ivfpq":
        return f"nlist{int(params['nlist'])}-m{int(params['m'])}"
    if kind == "binary":
        return "sign"
    raise ValueError(f"unknown first stage {kind!r}; known: {list(TYPES)}")


def _check_build(kind: str, params: dict, n: int, dim: int) -> dict:
    """Effective build parameters; impossible values are refused (ValueError), never adjusted."""
    p = {**default_build_params(kind, n, dim), **{k: v for k, v in (params or {}).items() if v is not None}}
    if kind == "hnsw":
        for k in ("M", "efConstruction"):
            if not isinstance(p[k], int) or isinstance(p[k], bool) or not (2 <= p[k] <= 4096):
                raise ValueError(f"hnsw {k} must be an integer in [2, 4096], not {p[k]!r}")
        return {"M": p["M"], "efConstruction": p["efConstruction"]}
    if kind == "ivfpq":
        nl, m = p["nlist"], p["m"]
        if not isinstance(nl, int) or isinstance(nl, bool) or not (1 <= nl <= 1 << 20):
            raise ValueError(f"ivfpq nlist must be a positive integer, not {nl!r}")
        if not isinstance(m, int) or isinstance(m, bool) or m < 1 or dim % m:
            raise ValueError(f"ivfpq m = {m!r} must divide the width {dim}")
        if n < nl:
            raise ValueError(f"ivfpq nlist {nl} is above the {n} rows to index")
        return {"nlist": nl, "m": m}
    if kind == "binary":
        return {}
    raise ValueError(f"unknown first stage {kind!r}; known: {list(TYPES)}")


def _train_sample(shards: ShardSet, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    size = min(TRAIN_MAX, n)
    rows = np.sort(np.random.default_rng(seed).choice(n, size=size, replace=False)) if size < n else np.arange(n)
    return rows, shards.gather(rows)


def _file_entry(f: Path) -> dict:
    return {f.name: {"sha256": _file_sha(f), "bytes": f.stat().st_size}}


def build_first_stage(kind: str, shards: ShardSet, out: Path, params: dict | None = None, *, seed: int,
                      log=None) -> dict:
    """Build one first stage over every row of ``shards`` into ``out`` (``ann/<set>/<kind>/<key>/``):
    the index file and ``meta.json`` (no wall-clock value; parameters, coverage, file sha256 and
    size). Returns that meta."""
    log = log or (lambda m: None)
    n, dim = shards.n, shards.dim
    p = _check_build(kind, params or {}, n, dim)
    key = build_key(kind, p)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / INDEX_FILE[kind]
    tmp = f.with_name(f".{f.name}.tmp-{os.getpid()}")
    trained_n = 0
    if kind == "binary":
        with open(tmp, "wb") as fh:
            for _, blk in shards.blocks():
                fh.write(np.packbits(blk > 0, axis=1).tobytes())
            fh.flush()
            os.fsync(fh.fileno())
    else:
        faiss = _faiss()
        desc = f"HNSW{p['M']},SQ8" if kind == "hnsw" else f"IVF{p['nlist']},PQ{p['m']}"
        index = faiss.index_factory(dim, desc, faiss.METRIC_INNER_PRODUCT)
        if kind == "hnsw":
            faiss.downcast_index(index).hnsw.efConstruction = int(p["efConstruction"])
        if kind == "ivfpq":
            faiss.extract_index_ivf(index).cp.seed = int(seed) % (1 << 31)
        rows, sample = _train_sample(shards, n, seed)
        log(f"{kind} {key}: training on {rows.shape[0]} rows")
        index.train(sample)
        trained_n = int(rows.shape[0])
        del sample
        done, step = 0, 0
        for _, blk in shards.blocks():
            index.add(blk)
            done += blk.shape[0]
            if done * 10 // max(1, n) > step or done == n:  # progress in 10 % steps
                step = done * 10 // max(1, n)
                log(f"{kind} {key}: added {done}/{n}")
        faiss.write_index(index, str(tmp))
        del index
    os.replace(tmp, f)
    meta = {"type": kind, "key": key, "params": p, "dim": dim, "n": n, "built_n": n, "trained_n": trained_n,
            "seed": seed, "coverage": fingerprint(shards.parts), "factory": None if kind == "binary" else (
                f"HNSW{p['M']},SQ8" if kind == "hnsw" else f"IVF{p['nlist']},PQ{p['m']}"),
            "metric": "inner_product", "files": _file_entry(f)}
    write_json(out / ANN_META, meta)
    return meta


def add_rows(kind: str, d: Path, shards: ShardSet) -> dict:
    """Add the rows of ``shards`` beyond the index's coverage (``compact``); returns the new meta. The
    index file must hold exactly ``meta.json: n`` rows and its coverage must be a prefix of the set."""
    meta = _read_json(d / ANN_META)
    lo = int(meta["n"])
    if fingerprint(shards.parts)[:len(meta["coverage"])] != meta["coverage"]:
        raise ValueError(f"{d}: the index does not cover a prefix of the vector set; rebuild it")
    why = check_build_files(d, meta)
    if why:
        raise ValueError(f"{d}: {why}; rebuild it")
    f = d / INDEX_FILE[kind]
    tmp = f.with_name(f".{f.name}.tmp-{os.getpid()}")
    if kind == "binary":
        nb = (int(meta["dim"]) + 7) // 8
        if f.stat().st_size != lo * nb:
            raise ValueError(f"{d}: codes.bin does not hold {lo} rows; rebuild it")
        with open(tmp, "wb") as fh:
            fh.write(f.read_bytes())
            for _, blk in shards.blocks(lo):
                fh.write(np.packbits(blk > 0, axis=1).tobytes())
    else:
        faiss = _faiss()
        index = faiss.read_index(str(f))
        if int(index.ntotal) != lo:
            raise ValueError(f"{d}: the index holds {index.ntotal} rows, meta.json says {lo}; rebuild it")
        for _, blk in shards.blocks(lo):
            index.add(blk)
        faiss.write_index(index, str(tmp))
    os.replace(tmp, f)
    meta.update(n=shards.n, coverage=fingerprint(shards.parts), files=_file_entry(f))
    write_json(d / ANN_META, meta)
    return meta


# --- the dense index -----------------------------------------------------------------------------

class DenseIndex:
    """A vector set with its row map, tombstones and the first stage chosen for it. The row map and
    shards may be given as loaders (``NoIndex`` on a large set loads them only for a restricted search)."""

    def __init__(self, corpus: Path, vset: str, vs: VecStore, rows: int, first, notes: list[str],
                 rowmap=None, shards=None, tomb=None, unavailable: str | None = None, loader=None):
        self.corpus, self.vset, self.vs, self.rows = corpus, vset, vs, rows
        self.first, self.notes = first, notes
        self.unavailable = unavailable
        self._rowmap, self._shards, self._tomb, self._loader = rowmap, shards, tomb, loader
        self._live_done = False
        self._live = None
        self._kind_masks: dict = {}

    def _load(self):
        if self._rowmap is None and self._loader is not None:
            self._rowmap, self._shards, self._tomb = self._loader()

    @property
    def rowmap(self) -> RowMap:
        self._load()
        return self._rowmap

    @property
    def shards(self) -> ShardSet:
        self._load()
        return self._shards

    @property
    def flat(self) -> FlatShards:
        if not hasattr(self, "_flat"):
            self._flat = self.first if isinstance(self.first, FlatShards) else FlatShards(self.shards)
        return self._flat

    @property
    def live(self):
        if not self._live_done:
            known = self.rowmap.known()
            tomb = self._tomb
            if tomb is not None and tomb.size:
                known = known.copy()
                known[tomb[tomb < self.rowmap.n]] = False
            self._live = None if known.all() else known
            self._live_done = True
        return self._live

    @property
    def kind(self) -> str:
        return self.first.kind if self.first is not None else "none"

    def base_mask(self, kinds) -> np.ndarray | None:
        key = tuple(sorted(set(kinds or ())))
        if key not in self._kind_masks:
            km = self.rowmap.kind_mask(kinds) if kinds else None
            live = self.live
            m = live if km is None else (km if live is None else km & live)
            self._kind_masks[key] = m
        return self._kind_masks[key]

    def restricted_rows(self, *, kinds=None, paper_id=None, allowed_papers=None) -> np.ndarray | None:
        """The rows of a restriction small enough to search exactly without a first stage (a paper,
        or a mask / filter of ≤ ``SMALL_EXACT_ROWS`` rows); None when the restriction is larger."""
        base = self.base_mask(kinds)
        if paper_id is not None:
            if allowed_papers is not None and paper_id not in allowed_papers:
                return np.zeros(0, dtype=np.int64)
            rows = self.rowmap.paper_rows(paper_id)
            return rows[base[rows]] if base is not None else rows
        m = base
        if allowed_papers is not None:
            fm = self.rowmap.paper_mask(allowed_papers)
            m = fm if m is None else (fm & m)
        if m is None or int(m.sum()) > SMALL_EXACT_ROWS:
            return None
        return np.nonzero(m)[0]

    def _first_and_delta(self, q, limit, mask, params, eff, stage=None):
        fs = stage or self.first
        r1, s1 = fs.candidates(q, limit, row_mask=mask, params=params, eff=eff)
        if fs.covered < self.shards.n:  # the delta: rows the index does not hold
            r2, s2 = self.flat.candidates(q, limit, row_mask=mask, lo=fs.covered)
            r1, s1 = _cands(np.concatenate([r1, r2]), np.concatenate([s1, s2]), limit)
        return r1

    def search(self, qvec, limit: int, *, kinds=None, paper_id=None, allowed_papers=None, params=None,
               stage=None, eff=None) -> tuple:
        """``([(row, cosine)], info)``; ``allowed_papers``: a set of paper ids (filters) or None.
        ``stage`` / ``eff``: measure another first stage with fixed effective parameters (recall check)."""
        p = params or {}
        q = np.asarray(qvec, dtype=np.float32).reshape(-1)
        sh = self.shards
        if sh.dim and q.shape[0] != sh.dim:
            raise ValueError(f"vector dimension mismatch: stored [{sh.dim}], query {q.shape[0]}")
        fs = stage or self.first
        info: dict = {"first_stage": fs.kind, "ann_key": fs.key, "vector_set": self.vset, "rows": sh.n,
                      "delta_rows": sh.n - fs.covered if fs.kind not in ("flat", "none") else 0,
                      "exact": fs.kind in ("flat", "none"), "ef_search": None, "nprobe": None, "rescore": None,
                      "filter_short": False}
        base = self.base_mask(kinds)
        flat = self.flat

        def done(rows, path, **extra):
            info.update(path=path, **extra)
            return _final(sh, q, rows, limit), info

        if paper_id is not None:
            rows = self.restricted_rows(kinds=kinds, paper_id=paper_id, allowed_papers=allowed_papers)
            info.update(exact=True, searched_rows=int(rows.size))
            return done(flat.row_candidates(q, rows, limit)[0], "exact_paper")
        small = self.restricted_rows(kinds=kinds, allowed_papers=allowed_papers) \
            if (base is not None or allowed_papers is not None) else None
        if fs.kind == "none":
            if small is None:
                raise DenseRefused(NO_FIRST_STAGE)  # dense_search decides this before embedding
            info.update(exact=True, searched_rows=int(small.size))
            return done(flat.row_candidates(q, small, limit)[0],
                        "exact_filtered" if allowed_papers is not None else "exact_masked")
        if allowed_papers is not None:
            fmask = self.rowmap.paper_mask(allowed_papers)
            if base is not None:
                fmask &= base
            nf = int(fmask.sum())
            info["filtered_rows"] = nf
            if fs.kind == "flat":
                info["searched_rows"] = nf
                return done(flat.candidates(q, limit, row_mask=fmask)[0], "exact_filtered")
            if small is not None:
                info.update(exact=True, searched_rows=int(small.size))
                return done(flat.row_candidates(q, small, limit)[0], "exact_filtered")
            lim = min(OVERFETCH * limit, MAX_FETCH)
            e = dict(eff) if eff else fs.effective(lim, p)
            e["rescore"] = min(max(e["rescore"] * OVERFETCH, lim), MAX_FETCH)
            info.update(e)
            rows = self._first_and_delta(q, lim, base, p, e, stage)
            hits = [h for h in _final(sh, q, rows, lim) if fmask[h[0]]]
            if len(hits) >= limit:
                info.update(path="overfetch", overfetch=OVERFETCH)
                return hits[:limit], info
            if nf <= FILTER_EXACT_MAX_ROWS:
                info.update(exact=True, searched_rows=nf)
                return done(flat.candidates(q, limit, row_mask=fmask)[0], "exact_filtered")
            info.update(path="overfetch_short", overfetch=OVERFETCH, filter_short=True)
            return hits, info
        if fs.kind == "flat":
            info["searched_rows"] = int(sh.n if base is None else base.sum())
            return done(flat.candidates(q, limit, row_mask=base)[0], "exact")
        if small is not None:
            info.update(exact=True, searched_rows=int(small.size))
            return done(flat.row_candidates(q, small, limit)[0], "exact_masked")
        e = dict(eff) if eff else fs.effective(limit, p)
        info.update(e)
        rows = self._first_and_delta(q, limit, base, p, e, stage)
        info["candidates"] = fs.last_candidates
        return done(rows, "first_stage")


_CACHE: dict = {}


def clear_cache() -> None:
    _CACHE.clear()


def _release_first_stage(corpus: Path) -> str | None:
    d = _read_json(Path(corpus) / "release.json").get("defaults") or {}
    v = d.get("first_stage")
    return v if isinstance(v, str) and v else None


def _choose(corpus: Path, vset: str, rows: int, prefer: str | None, key: str | None) -> tuple[str, str | None, bool]:
    """``(kind, key, explicit)``; a given build key is explicit too."""
    if prefer and prefer != "auto":
        return prefer, key, True
    rel = _release_first_stage(corpus)
    if rel:
        kind, _, k = rel.partition("/")
        return kind, key or k or None, bool(key)
    m = _read_json(ann_dir(corpus, vset) / ANN_META).get("default") or {}
    if m.get("type") in TYPES or m.get("type") == "flat":
        return m["type"], key or m.get("key"), bool(key)
    if key:
        raise DenseRefused(f"ann_key {key!r} needs a first stage: give params.first_stage (no default is recorded)")
    return ("flat" if rows <= EXACT_MAX_ROWS else "none"), None, False


def _stage_dir(corpus: Path, vset: str, kind: str, key: str | None) -> tuple[Path | None, str | None]:
    base = ann_dir(corpus, vset) / kind
    if key:
        if not _KEY_RE.match(key):
            raise DenseRefused(f"bad ann_key {key!r}")
        d = base / key
        return (d, key) if (d / ANN_META).is_file() else (None, key)
    top = _read_json(ann_dir(corpus, vset) / ANN_META)
    k = ((top.get("types") or {}).get(kind) or {}).get("default_key")
    if k and (base / k / ANN_META).is_file():
        return base / k, k
    keys = sorted(p.parent.name for p in base.glob(f"*/{ANN_META}")) if base.is_dir() else []
    return (base / keys[0], keys[0]) if keys else (None, None)


def _digest(p: Path):  # content digests, never timestamps (PKG-175 C-rule)
    try:
        return _sha(Path(p).read_bytes())
    except OSError:
        return None


def open_index(corpus, model_id: str, prefer: str | None = None, *, key: str | None = None,
               vector_set: str | None = None, store=None) -> DenseIndex | None:
    """The dense index of ``model_id`` in ``corpus`` (see the module notes); None when the corpus has
    no vector set for it (the caller uses its own vectors). ``store``: the record source for the
    row map (``iter_chunk_info``) when the corpus has no chunk-stage shards."""
    corpus = Path(corpus)
    if prefer is not None and prefer not in FIRST_STAGES:
        raise DenseRefused(f"unknown first stage {prefer!r}; known: {list(FIRST_STAGES)}")
    vset = vector_set or vector_set_name(model_id)
    own = vector_set_name(model_id)
    if vector_set and (not _SET_RE.match(vector_set) or ".." in vector_set
                       or not (vector_set == own or vector_set[len(own):len(own) + 1] in ("@", "~", "+", ".")
                               and vector_set.startswith(own))):
        raise DenseRefused(f"vector_set {vector_set!r} is not a set of {model_id} (vectors/<slug>[@dims…])")
    vs = VecStore(corpus / "vectors" / vset) if (corpus / "vectors" / vset / "meta.json").is_file() else None
    if vs is None or not vs.meta().get("shards"):
        if vector_set:
            raise DenseRefused(f"no vector set vectors/{vector_set} in {corpus}")
        return None
    adir = ann_dir(corpus, vset)
    builds = sorted(adir.glob(f"*/*/{ANN_META}")) if adir.is_dir() else []
    ck = (str(vs.dir.resolve()), prefer, key, vector_set, faiss_available(), _digest(vs.meta_path),
          _digest(adir / ANN_META), _digest(corpus / "release.json"), _digest(corpus / "state" / "chunk.json"),
          tuple((str(b), _digest(b)) for b in builds))
    if ck in _CACHE:
        return _CACHE[ck]
    rows = vs.rows_total()
    kind, k, explicit = _choose(corpus, vset, rows, prefer, key)
    notes: list[str] = []

    def loader():
        rm = load_rowmap(vs, **record_sources(corpus, vs, store))
        sh = ShardSet(vs)
        if rm.n != sh.n or not np.array_equal(rm.ids, _part_ids(vs, sh.parts)):
            raise PartMissing(f"{vs.dir}: the row map does not match the vector set")
        return rm, sh, vs.tombstones()

    def none_index():
        return DenseIndex(corpus, vset, vs, rows, NoIndex(), notes, unavailable=NO_FIRST_STAGE, loader=loader)

    if kind == "none":
        return none_index()
    if kind == "flat" and rows > EXACT_MAX_ROWS and not explicit:
        notes.append(f"vectors/{vset} has {rows} rows (> {EXACT_MAX_ROWS}) and no first stage: exact shards used; "
                     f"build one: scripts/paperparse-index run ann --model {model_id}")
    first_meta = d = None
    if kind != "flat":
        why = None
        d, k = _stage_dir(corpus, vset, kind, k)
        if d is None:
            why = f"first stage {kind}{'/' + k if k else ''} is not built"
        else:
            first_meta = _read_json(d / ANN_META)
            cov = first_meta.get("coverage") or []
            parts_fp = fingerprint(vs.parts())
            bad = check_build_files(d, first_meta)
            if bad:
                why = f"first stage {kind}/{k} is damaged: {bad}"
            elif parts_fp[:len(cov)] != cov or int(first_meta.get("n", -1)) != sum(c[2] for c in cov):
                why = f"first stage {kind}/{k} is out of date with vectors/{vset}"
            elif not faiss_available():
                why = f"first stage {kind} unavailable (faiss is not importable)"
        if why:
            if explicit:
                raise DenseRefused(why)
            if rows > EXACT_MAX_ROWS:
                di = none_index()
                di.unavailable_reason = why  # echoed in params.dense; degraded says only "no first-stage index"
                return di
            notes.append(f"{why}; exact shards used")
            kind, first_meta = "flat", None
    elif key:
        raise DenseRefused("ann_key applies to a first stage, not to flat")
    rowmap, shards, tomb = loader()
    if kind == "flat":
        first = FlatShards(shards)
    else:
        tuned = (_read_json(adir / ANN_META).get("tuned") or {}).get(f"{kind}/{k}")
        if tuned:
            first_meta = {**first_meta, "tuned": tuned}
        try:
            first = open_stage(kind, d, shards, first_meta)
        except DenseRefused as e:
            if explicit or rows > EXACT_MAX_ROWS:
                raise
            notes.append(f"{e}; exact shards used")
            first = FlatShards(shards)
    di = DenseIndex(corpus, vset, vs, rows, first, notes, rowmap, shards, tomb)
    _CACHE.clear()  # one open index per process is enough (CLI); keeps memory bounded
    _CACHE[ck] = di
    return di


def _is_restricted(kinds, paper_id, filters) -> bool:
    return paper_id is not None or bool(filters) or (kinds is not None and not DEFAULT_KINDS5 <= set(kinds))


def dense_search(di: DenseIndex, store, qvec, *, kinds, paper_id=None, filters=None, limit: int,
                 params: dict | None = None, info: dict | None = None) -> list[tuple[str, float]]:
    """``[(chunk_id, cosine)]`` best first (float64 order, ties by row number). ``qvec``: a vector or a
    callable that returns one (called only when there is something to search). ``info`` receives the
    effective parameters, the path taken, notes and, when dense is unavailable, ``unavailable``. Rows
    whose record text changed since they were embedded (stale), missing records and second copies of
    a chunk id are skipped before the cut: the search is repeated deeper (up to ``MAX_FETCH``) until
    ``limit`` valid rows are found or the candidates run out."""
    info = {} if info is None else info
    info["filtered"] = bool(filters)
    notes = list(di.notes)
    allowed = set(store.papers_matching(filters)) if filters else None
    if di.unavailable:
        restricted = _is_restricted(kinds, paper_id, filters)
        if not restricted or (paper_id is None and di.restricted_rows(
                kinds=kinds, allowed_papers=allowed) is None):
            info.update(first_stage="none", unavailable=di.unavailable, vector_set=di.vset, rows=di.rows,
                        unavailable_reason=getattr(di, "unavailable_reason", None))
            if notes:
                info["notes"] = notes
            return []
    q = qvec() if callable(qvec) else qvec
    t0 = time.perf_counter()
    rm = di.rowmap
    fetch, keep, stale, dup = limit, [], 0, 0
    while True:
        hits, sinfo = di.search(q, fetch, kinds=kinds, paper_id=paper_id, allowed_papers=allowed, params=params)
        cids = [rm.chunk_id(r) for r, _ in hits]
        cur = store.chunk_shas(cids) if (cids and hasattr(store, "chunk_shas")) else None
        keep, seen, stale, dup = [], set(), 0, 0
        for (r, s), c in zip(hits, cids):
            if cur is not None:
                h = cur.get(c)
                if h is None or int(h[:16], 16) != int(rm.sha8[r]):
                    stale += 1
                    continue
            if c in seen:
                dup += 1
                continue
            seen.add(c)
            keep.append((c, s))
        if len(keep) >= limit or len(hits) < fetch or fetch >= MAX_FETCH:
            break
        est = -(-fetch * limit // max(1, len(keep))) * 2  # the depth the valid share seen so far needs, × 2
        fetch = min(MAX_FETCH, max(4 * fetch, est))
    info.update(sinfo)
    info.update(stale_dropped=stale, duplicate_dropped=dup, fetched=fetch)
    if stale:
        notes.append(f"dense: {stale} row(s) skipped whose record changed or vanished since it was embedded "
                     f"(run paperparse-corpus embed to refresh the vectors)")
    if notes:
        info["notes"] = notes
    info["dense_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    return keep[:limit]


# --- incremental adds (the delta) ----------------------------------------------------------------

def delta_plan(vs: VecStore, rm: RowMap, records: list[dict], *, kinds, equation_dense: str = "all",
               paper_id: str | None = None) -> tuple[list[dict], dict]:
    """``(records to embed, {reason: rows to tombstone})`` for the current ``records`` (all of the
    corpus, or of ``paper_id``; dicts with ``chunk_id, paper_id, kind, text_embed, text_sha256, meta``).
    Selected = the embed stage's rule (``kinds``, ``equation_dense``, non-empty text). A selected
    record without a live row of the same text hash is embedded; live rows of an older text of a
    record (``changed``) and live rows of records that no longer exist (``deleted``) are tombstoned."""
    kinds = set(kinds)
    sel = []
    for r in records:
        k = r.get("kind")
        if k not in kinds or not (r.get("text_embed") or "").strip():
            continue
        if k == "equation" and (equation_dense == "none" or
                                (equation_dense == "numbered" and not (r.get("meta") or {}).get("number"))):
            continue
        sel.append(r)
    tomb = vs.tombstones()
    live = rm.known().copy()
    live[tomb[tomb < rm.n]] = False
    live_rows = np.nonzero(live)[0]
    if paper_id is not None:
        live_rows = np.intersect1d(live_rows, rm.paper_rows(paper_id))
    lids = rm.ids[live_rows]
    o = np.argsort(lids, kind="stable")
    lids_s, lrows_s = lids[o], live_rows[o]
    todo, changed = [], []
    if sel:
        b = _encode_ids([r["chunk_id"] for r in sel])
        lo = np.searchsorted(lids_s, b, "left")
        hi = np.searchsorted(lids_s, b, "right")
        want = _sha8([r["text_sha256"] for r in sel])
        for i, r in enumerate(sel):
            rows = lrows_s[lo[i]:hi[i]]
            if not rows[rm.sha8[rows] == want[i]].size:
                todo.append(r)
            changed.extend(rows[rm.sha8[rows] != want[i]].tolist())
    cur = _encode_ids([r["chunk_id"] for r in records]) if records else np.zeros(0, dtype=ID_DTYPE)
    deleted = live_rows[~np.isin(lids, cur)].tolist()
    return todo, {"changed": np.unique(np.asarray(changed, np.int64)), "deleted": np.unique(np.asarray(deleted, np.int64))}


def append_delta(vs: VecStore, records: list[dict], vecs: np.ndarray, dead_rows, info_source=None,
                 base_source=None, **provenance) -> dict | None:
    """Write ``records`` (with their float16 ``vecs`` and their facts as embedded) as the next
    ``delta-NNNN`` part and switch the tombstones in the same ``meta.json`` write; extend the row map.
    ``provenance`` (source, endpoint, model, server version) goes into the part's meta entry. Returns
    that entry (None when nothing was written)."""
    entry = None
    dead = np.asarray(dead_rows, dtype=np.int64)
    tomb = np.concatenate([vs.tombstones(), dead]) if dead.size else None
    if records:
        entry = vs.write_part("deltas", vs.next_part_name("deltas"), [r["chunk_id"] for r in records], vecs,
                              rows_for_records(records), tombstones=tomb, **provenance)
    elif tomb is not None:
        vs.set_tombstones(tomb)
    load_rowmap(vs, info_source, base_source=base_source)
    clear_cache()
    return entry
