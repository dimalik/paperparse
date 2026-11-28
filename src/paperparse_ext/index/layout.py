"""Paths under the index directory, atomic file writes, and ``index.json`` (``paperparse-index/1``).

``index.json`` is written by ``init`` and never edited by a stage. The build parameters of these
stages (roots, sample, seed, shard size, workers, gate thresholds under ``gates``) are keys here with
today's values as defaults; later packages add their own keys.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

__all__ = ["INDEX_SCHEMA", "DEFAULT_SEED", "DEFAULT_SHARD_PAPERS", "INIT_KEYS", "UPDATABLE_KEYS", "Layout", "tmp_path",
           "write_bytes_atomic", "write_text_atomic", "write_json_atomic", "dumps_line", "new_config",
           "read_config", "config_diff", "git_commit", "repo_root", "SHARD_FORMAT", "INVENTORY_FORMAT",
           "IDS_FORMAT", "BUNDLE_FORMAT", "ARXIV_META_FORMAT", "QUALITY_FORMAT", "CATALOG_FORMAT", "CORPUS_FORMAT",
           "VECTORS_FORMAT", "EMBED_FORMAT", "REFS_FORMAT", "TABLE_GRID_FORMAT", "ANN_FORMAT", "CARDS_FORMAT",
           "DERIVE_FORMAT", "FORMAT_NAMES"]

INDEX_SCHEMA = "paperparse-index/1"
DEFAULT_SEED = 20261127
DEFAULT_SHARD_PAPERS = 1000

# --- output format versions ---------------------------------------------------------------------
# Shared code (this module, stages.py, corpus/bundle.py, lit/ids.py, lit/local.py) is NOT hashed as
# whole files: a comment edit or a release must not force a redo. Instead each stage's code hash
# covers its own module file (plus corpus/chunker.py for chunk) and the version constants below that
# its output bytes depend on. Bump a constant by hand in the same commit that changes those bytes.
#
# Bumping SHARD_FORMAT invalidates every stage that writes canonical JSON lines or gzip shards
# (inventory, chunk): ``dumps_line`` (key order, separators, ensure_ascii), the gzip settings
# (mtime=0, no file name, GZIP_LEVEL) and the shard naming (``shard-NNNN``).
SHARD_FORMAT = 1
# Bumping INVENTORY_FORMAT invalidates inventory, bundle and chunk: the inventory row fields, the
# statuses and their rules (bad_json / no_md / bad_stem / dedupe / sampling with ``sample_key``),
# ``find_parse_json``'s acceptance of a parser JSON, ``kept_rows`` and ``id_line``.
INVENTORY_FORMAT = 1
# Bumping IDS_FORMAT invalidates inventory (and so, through its shards, everything after it): arXiv id
# normalisation (``lit.ids.norm_arxiv``, the stem rules) and first-page stamp reading
# (``lit.local.first_page_ids``).
IDS_FORMAT = 1
# Bumping BUNDLE_FORMAT invalidates bundle (and so chunk through its shards): the bundle manifest's
# keys and values, the link rules (hard / symlink / fallback) and the files linked into a bundle.
BUNDLE_FORMAT = 1
# Bumping ARXIV_META_FORMAT invalidates meta (and so identity through its shards): ``index/arxivmeta.py``
# — the record fields of ``meta/arxiv-meta.jsonl``, the Atom parser, the snapshot reader, the
# whitespace and date rules, and how a response entry is matched to a requested id.
ARXIV_META_FORMAT = 1
# Bumping QUALITY_FORMAT invalidates identity: ``index/textmatch.py`` — title folding, ``title_sim``,
# ``abstract_f1``, the rounding, the parsed title / abstract rule, and the ``meta/quality.jsonl`` fields.
# 2: Greek letters (LaTeX commands and characters) fold to their names instead of being deleted.
QUALITY_FORMAT = 2
# Bumping CATALOG_FORMAT invalidates identity: the catalog rows it writes through ``lit.resolve.upsert``
# and ``lit.catalog.add_version`` (work-id derivation, identifier normalisation, version matching).
CATALOG_FORMAT = 1
# Bumping CORPUS_FORMAT invalidates lex (PKG-172): the corpus.sqlite content written by
# ``corpus/db.py`` (DDL, the rows ``bulk_load`` / ``set_attrs`` insert, the header split into FTS
# columns, ``meta`` keys, ``chunk_df`` and its ``DF_MIN_DOC``) and ``corpus/chunker.index_text``.
CORPUS_FORMAT = 3  # 2: chunk_len removed (exact re-scoring reads chunk_fts_docsize), chunk_df only doc >= 1000
# 3 (PKG-176): cite_fts / row_fts, chunk.context, the context FTS column filled, n_chunks / kinds over chunk_fts only
# Bumping VECTORS_FORMAT invalidates embed (PKG-173): the vector shard files of ``corpus/vecstore.py``
# (``.f16.npy`` / ``.ids.npy`` layout, id dtype, the ``meta.json`` keys).
VECTORS_FORMAT = 1
# Bumping EMBED_FORMAT invalidates embed: how ``corpus/embed.py`` turns a response into a stored vector
# (request body for local / hosted endpoints, truncation, width fitting, L2 normalisation, float16)
# and the registry's document templates (``corpus/models.py``; the model's own fields are hashed as inputs).
EMBED_FORMAT = 1
# Bumping REFS_FORMAT invalidates refs (PKG-175): the shared code its shards and edges depend on —
# ``corpus.chunker.split_sentences`` (mention ``sentence_index``), ``lit.ids`` (``norm_arxiv``,
# ``norm_doi``, ``title_key``, ``surname``) and the catalog API it writes edges and stubs through.
REFS_FORMAT = 1
# Bumping TABLE_GRID_FORMAT invalidates chunk (PKG-176): the shared code ``table_row`` records depend on —
# ``chandra.htmlmd.table_grid`` / ``soup_of`` (cell text, span placement).
TABLE_GRID_FORMAT = 1
# Bumping ANN_FORMAT invalidates ann (PKG-174): what ``corpus/vindex.py`` and ``index/annrecall.py`` write
# under ``ann/<set>/`` and ``vectors/<set>/rowmap.npz`` (index factories, training sample rule, binary
# codes layout, build keys, meta keys, the row map arrays) and how the recall check measures and chooses.
ANN_FORMAT = 1
# Bumping CARDS_FORMAT invalidates cards (PKG-178): the card templates of ``corpus/cards.py`` (card0 / card1
# lines, labels, de-duplication, the fallback of card1 to card0, the arXiv fallback), the card file
# ``corpus/db.py: write_card_db`` writes (DDL, row order, ``card_meta``, ``card_rows_digest``) and the card
# vector files (``cards.write_card_vectors``).
CARDS_FORMAT = 2  # 2: card1 files without the keyword_in_text table (facet.in_text, PKG-177)
# Bumping DERIVE_FORMAT invalidates derive (PKG-188): the computation of ``findbench.ladder.derive_vector_set``
# (Matryoshka cut and renormalisation, int8 scales on the seeded sample, the dequantised float16 shards).
DERIVE_FORMAT = 1
FORMAT_NAMES = ("SHARD_FORMAT", "INVENTORY_FORMAT", "IDS_FORMAT", "BUNDLE_FORMAT", "ARXIV_META_FORMAT",
                "QUALITY_FORMAT", "CATALOG_FORMAT", "CORPUS_FORMAT", "VECTORS_FORMAT", "EMBED_FORMAT",
                "REFS_FORMAT", "TABLE_GRID_FORMAT", "ANN_FORMAT", "CARDS_FORMAT", "DERIVE_FORMAT")
# Keys set from the command line by ``init`` that change output bytes; a second ``init`` must give the
# same values. ``UPDATABLE_KEYS`` change no output byte: a second ``init`` that gives them updates them.
INIT_KEYS = ("parsed_roots", "sample", "seed", "shard_papers")
UPDATABLE_KEYS = ("workers", "expected_papers")


class Layout:
    """Every path a stage writes, relative to the index directory (design §2.2)."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    @property
    def config(self) -> Path:
        return self.root / "index.json"

    @property
    def lock(self) -> Path:
        return self.root / ".lock"

    @property
    def state(self) -> Path:
        return self.root / "state"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def run(self) -> Path:
        return self.root / "run"

    @property
    def papers(self) -> Path:
        return self.root / "papers"

    @property
    def chunks(self) -> Path:
        return self.root / "chunks"

    @property
    def vectors(self) -> Path:
        return self.root / "vectors"

    @property
    def inventory(self) -> Path:
        return self.root / "inventory.jsonl"

    @property
    def ids(self) -> Path:
        return self.root / "ids.txt"

    def manifest(self, stage: str) -> Path:
        return self.state / f"{stage}.json"

    def report_json(self, stage: str) -> Path:
        return self.reports / f"{stage}.json"

    def report_md(self, stage: str) -> Path:
        return self.reports / f"{stage}.md"

    def log(self, stage: str) -> Path:
        return self.logs / f"{stage}.log"

    def ensure(self) -> None:
        for d in (self.root, self.state, self.reports, self.logs, self.run):
            d.mkdir(parents=True, exist_ok=True)


# --- atomic writes ------------------------------------------------------------------------------

def tmp_path(path: Path) -> Path:
    """``.<name>.tmp-<pid>`` beside ``path``; removed at the next stage start if its pid is dead."""
    path = Path(path)
    return path.with_name(f".{path.name}.tmp-{os.getpid()}")


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_path(path)
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_text_atomic(path: Path, text: str) -> None:
    write_bytes_atomic(path, text.encode("utf-8"))


def write_json_atomic(path: Path, obj, *, indent: int | None = 1) -> None:
    write_text_atomic(path, json.dumps(obj, ensure_ascii=False, indent=indent, sort_keys=True) + "\n")


def dumps_line(obj) -> str:
    """One canonical JSON line (sorted keys, no spaces): byte-identical for equal objects."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


# --- index.json ---------------------------------------------------------------------------------

def repo_root() -> Path:
    """The checkout this module runs from (``src/paperparse_ext/index`` → three levels up)."""
    return Path(__file__).resolve().parents[3]


def git_commit(repo: Path | None = None) -> str:
    try:
        r = subprocess.run(["git", "-C", str(repo or repo_root()), "rev-parse", "HEAD"], capture_output=True,
                           text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def new_config(*, parsed_roots: list[str | Path], expected_papers: int | None = None, sample: int | None = None,
               seed: int = DEFAULT_SEED, shard_papers: int = DEFAULT_SHARD_PAPERS, workers: int | None = None,
               rich: bool = True) -> dict:
    """A new ``index.json``. ``rich`` (PKG-176; ``init --no-rich`` = False): the rich records of the chunk
    stage are on, so ``chunk`` needs ``refs`` (stage order inventory → bundle → meta → identity → refs
    → chunk → lex)."""
    roots = [str(Path(os.path.abspath(r))) for r in parsed_roots]
    return {
        "schema": INDEX_SCHEMA,
        "build_id": f"pilot-{sample}" if sample else "full",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git_commit(),
        "parsed_roots": roots,
        "expected_papers": expected_papers,
        "sample": sample,
        "seed": seed,
        "shard_papers": shard_papers,
        "workers": workers if workers else (os.cpu_count() or 1),
        "equation_dense": "all",
        "rich": bool(rich),
        "models": {},
        "vllm_version": "",
        "gates": {},
    }


def read_config(root: str | Path) -> dict:
    """Raises FileNotFoundError when the directory has no ``index.json``; ValueError when it is not ours."""
    p = Layout(root).config
    with open(p, encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict) or cfg.get("schema") != INDEX_SCHEMA:
        raise ValueError(f"{p} is not a {INDEX_SCHEMA} file")
    return cfg


def config_diff(old: dict, new: dict, keys=INIT_KEYS) -> dict:
    """``{key: {"existing": a, "given": b}}`` for every init key whose value differs."""
    return {k: {"existing": old.get(k), "given": new.get(k)} for k in keys if old.get(k) != new.get(k)}
