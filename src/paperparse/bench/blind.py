"""Helpers for the blind tiers (`test`, `gen`, `shadow`) of the benchmark (addendum §27.1).
The open folds `dev` and `dev2` are not blind (`is_blind` is false for them).

* Gold roots: dev, dev2 and test gold lives in ``bench/gold/``, the generalization set in
  ``bench/gold_gen/``, the shadow fold C (PKG-20261119-107) in ``bench/gold_shadow/``
  (`gold_root_for`).
* `gen` and `shadow` are the unattended splits (`is_unattended`): they behave the same in
  every code path. Wherever this module says "generalization paper", a shadow paper is
  treated the same way.
* Effective splits come from the active set (`split_map`), so a reserve that replaced a
  test paper is treated as test everywhere.
* Generator crashes on a generalization paper are recorded as (stage, exception class)
  only, in ``<gold_root>/<paper_id>/generator_errors.json``; such a paper is unusable.
  Nothing about the paper's content is recorded or printed.
* `public_tag` decides which tags a gen-split report may show.
"""

from __future__ import annotations

import json
from pathlib import Path

from paperparse.bench.manifest import (
    BLIND_SPLITS,
    DEFAULT_MANIFEST,
    PROJECT_ROOT,
    UNATTENDED_SPLITS,
    active_entries,
    load_manifest,
)

__all__ = ["BLIND_SPLITS", "UNATTENDED_SPLITS", "GOLD_ROOT", "GOLD_GEN_ROOT",
           "GOLD_SHADOW_ROOT", "GEN_TAGS", "gold_root_for", "is_blind", "is_unattended",
           "split_map", "public_tag", "ERRORS_FILE", "record_generator_error",
           "clear_generator_error", "generator_errors"]

GOLD_ROOT = PROJECT_ROOT / "bench" / "gold"
GOLD_GEN_ROOT = PROJECT_ROOT / "bench" / "gold_gen"
GOLD_SHADOW_ROOT = PROJECT_ROOT / "bench" / "gold_shadow"
# tags a gen-split report may show (besides "style:*")
GEN_TAGS = frozenset({"two_column", "single_column", "cross_block", "body_only"})
ERRORS_FILE = "generator_errors.json"


def is_blind(split: str) -> bool:
    return split in BLIND_SPLITS


def is_unattended(split: str) -> bool:
    """`gen` and `shadow`: gold built unattended in the split's own root."""
    return split in UNATTENDED_SPLITS


def gold_root_for(split: str, *, dev_root: Path = GOLD_ROOT,
                  gen_root: Path = GOLD_GEN_ROOT,
                  shadow_root: Path = GOLD_SHADOW_ROOT) -> Path:
    """The gold root of a split: `gen_root` for `gen`, `shadow_root` for `shadow`, else
    `dev_root`."""
    if split == "gen":
        return Path(gen_root)
    if split == "shadow":
        return Path(shadow_root)
    return Path(dev_root)


def split_map(manifest_path: str | Path = DEFAULT_MANIFEST,
              active_path: str | Path | None = None) -> dict[str, str]:
    """paper_id -> effective split: the active set first, then the manifest's own split
    for papers that are not active (e.g. unused reserves)."""
    out = {p.paper_id: p.split for p in load_manifest(manifest_path).papers}
    out.update({e.paper_id: e.split for e in active_entries(manifest_path, active_path)})
    return out


def public_tag(split: str, tag: str) -> bool:
    """Whether `tag` may appear in a report of `split` (gen and shadow: style, columns,
    cross_block, body_only only)."""
    if not is_unattended(split):
        return True
    return tag.startswith("style:") or tag in GEN_TAGS


def generator_errors(gold_dir: Path) -> dict[str, str]:
    """stage -> exception class recorded for this paper (empty if none)."""
    p = Path(gold_dir) / ERRORS_FILE
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"unknown": "corrupt generator_errors.json"}
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def _write(gold_dir: Path, errs: dict[str, str]) -> None:
    p = Path(gold_dir) / ERRORS_FILE
    if errs:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(dict(sorted(errs.items())), indent=1) + "\n", encoding="utf-8")
    else:
        p.unlink(missing_ok=True)


def record_generator_error(gold_dir: Path, stage: str, exc: BaseException) -> None:
    """Record that `stage` crashed on this paper (exception class only)."""
    errs = generator_errors(gold_dir)
    errs[stage] = type(exc).__name__
    _write(gold_dir, errs)


def clear_generator_error(gold_dir: Path, stage: str) -> None:
    errs = generator_errors(gold_dir)
    if stage in errs:
        del errs[stage]
        _write(gold_dir, errs)
