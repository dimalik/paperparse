"""Benchmark paper manifest (`bench/papers.yaml`), DESIGN §16.1 / §16.8, and the
authoritative active set (`bench/active.yaml`, addendum §27.1).

The manifest lists core papers and reserves. `python -m paperparse.bench.acquire --all`
applies the replacement rule and writes the active set: one entry per active paper with
its effective split (a reserve that replaces a paper inherits that paper's split).
Test generation, `paperparse-bench status` and the runner select papers and splits from
the active set only (`active_entries`), falling back to the manifest's core entries when
the file does not exist."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST: Path = PROJECT_ROOT / "bench" / "papers.yaml"
PAPERS_ROOT: Path = PROJECT_ROOT / "papers"

Style = Literal["neurips", "acl", "ieee", "icml", "acm", "iclr", "lncs", "revtex", "journal"]
Split = Literal["dev", "dev2", "test", "gen", "shadow"]
# `dev2` (PKG-20261117-57, protocol v2 fold B) is a second open development fold: reported
# exactly like `dev`, gold in bench/gold/. `test`, `gen` and `shadow` are blind.
# `shadow` (PKG-20261119-107, fold C) is a blind fold that is never opened: it behaves as
# `gen` in every code path (unattended gold in bench/gold_shadow/, restricted reports).
SPLITS: tuple[str, ...] = ("dev", "dev2", "test", "gen", "shadow")
OPEN_SPLITS: tuple[str, ...] = ("dev", "dev2")
BLIND_SPLITS: tuple[str, ...] = ("test", "gen", "shadow")
# blind splits whose gold is built unattended in its own root (no overrides, no review
# files, generator crashes recorded as stage and exception class only)
UNATTENDED_SPLITS: tuple[str, ...] = ("gen", "shadow")
ACTIVE_FILE = "active.yaml"  # next to the manifest


class PaperEntry(BaseModel):
    """One benchmark paper."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    paper_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    arxiv_id: str = Field(pattern=r"^(\d{4}\.\d{4,5}|[a-z-]+(\.[A-Z]{2})?/\d{7})$")
    # Pinned arXiv version. None: the latest version at first acquisition, recorded in
    # meta.json and kept from then on. Changing it refetches every arXiv artifact.
    arxiv_version: int | None = Field(default=None, ge=1)
    expected_title: str = Field(min_length=1)
    style: Style
    columns: Literal[1, 2]
    split: Split
    tags: list[str] = Field(default_factory=list)
    venue_pdf_url: HttpUrl | None = None
    core: bool


class Manifest(BaseModel):
    """The whole manifest; entry order is significant (reserve activation order)."""

    model_config = ConfigDict(extra="forbid")

    papers: list[PaperEntry]

    @model_validator(mode="after")
    def _unique_ids(self) -> "Manifest":
        for attr in ("paper_id", "arxiv_id"):
            seen: set[str] = set()
            for p in self.papers:
                value = getattr(p, attr)
                if value in seen:
                    raise ValueError(f"duplicate {attr}: {value}")
                seen.add(value)
        return self

    @property
    def core(self) -> list[PaperEntry]:
        return [p for p in self.papers if p.core]

    @property
    def reserves(self) -> list[PaperEntry]:
        return [p for p in self.papers if not p.core]

    def get(self, paper_id: str) -> PaperEntry:
        for p in self.papers:
            if p.paper_id == paper_id:
                return p
        raise KeyError(paper_id)


def load_manifest(path: str | Path = "bench/papers.yaml") -> Manifest:
    """Load and validate a manifest.

    A relative path is resolved against the current directory first, then the
    project root (so the default works from anywhere).
    """
    data = yaml.safe_load(_resolve(path).read_text(encoding="utf-8"))
    return Manifest.model_validate(data)


class ActiveEntry(BaseModel):
    """One paper of the active benchmark set (`bench/active.yaml`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    paper_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    split: Split
    substituted_for: str | None = None


class ActiveSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    papers: list[ActiveEntry]

    @model_validator(mode="after")
    def _unique(self) -> "ActiveSet":
        seen: set[str] = set()
        for p in self.papers:
            if p.paper_id in seen:
                raise ValueError(f"duplicate paper_id in active set: {p.paper_id}")
            seen.add(p.paper_id)
        return self


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = PROJECT_ROOT / p
    return p


def default_active_path(manifest_path: str | Path = DEFAULT_MANIFEST) -> Path:
    """`active.yaml` next to the manifest."""
    return _resolve(manifest_path).parent / ACTIVE_FILE


def load_active(path: str | Path) -> list[ActiveEntry]:
    """Load and validate an active-set file."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return ActiveSet.model_validate(data).papers


def write_active(path: str | Path, entries: list[ActiveEntry]) -> None:
    """Write the active set (validated first)."""
    ActiveSet(papers=entries)
    lines = ["# Active benchmark set, written by `python -m paperparse.bench.acquire --all`.",
             "# Authoritative for testgen, `paperparse-bench status` and the runner. Do not",
             "# hand-edit; a reserve that replaces a paper inherits that paper's split.",
             yaml.safe_dump({"papers": [e.model_dump() for e in entries]}, sort_keys=False)]
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(p)


def active_entries(manifest_path: str | Path = DEFAULT_MANIFEST,
                   active_path: str | Path | None = None) -> list[ActiveEntry]:
    """The active set: `active_path` (default: `active.yaml` next to the manifest) when it
    exists, else the manifest's core entries with their own splits. Every active paper
    must be in the manifest."""
    manifest = load_manifest(manifest_path)
    ap = Path(active_path) if active_path is not None else default_active_path(manifest_path)
    if not ap.is_file():
        return [ActiveEntry(paper_id=p.paper_id, split=p.split) for p in manifest.core]
    entries = load_active(ap)
    known = {p.paper_id for p in manifest.papers}
    unknown = [e.paper_id for e in entries if e.paper_id not in known]
    if unknown:
        raise ValueError(f"active set {ap} names papers not in the manifest: {', '.join(unknown)}")
    return entries


def paper_dir(paper_id: str, root: str | Path | None = None) -> Path:
    """`papers/<paper_id>/` under `root` (default: the project's `papers/`)."""
    return Path(root if root is not None else PAPERS_ROOT) / paper_id
