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
           "read_config", "config_diff", "git_commit", "repo_root"]

INDEX_SCHEMA = "paperparse-index/1"
DEFAULT_SEED = 20261127
DEFAULT_SHARD_PAPERS = 1000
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
               seed: int = DEFAULT_SEED, shard_papers: int = DEFAULT_SHARD_PAPERS, workers: int | None = None) -> dict:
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
