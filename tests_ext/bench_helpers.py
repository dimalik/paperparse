"""PKG-20261127-181: the query-set fixture index (``sets_helpers``) carried through ``lex`` and ``benchsets``
(fake local model), once per session; tests copy it before writing."""

from __future__ import annotations

from pathlib import Path

import sets_helpers as sh
from index_helpers import run, run_stage_offline

_SHARED: dict = {}


def bench_index(tmp_path_factory) -> Path:
    """lex + benchsets on the 12-paper fixture (read-only users; ``copy`` before writing)."""
    if "idx" not in _SHARED:
        idx = sh.copy_index(sh.shared_index(tmp_path_factory), tmp_path_factory.mktemp("bench181") / "idx")
        rc, out, err = run("run", "lex", "--index", idx)
        assert rc == 0, (out, err[-2000:])
        rc, out, err = run_stage_offline(idx, "benchsets")
        assert rc in (0, 1) and out.get("gate") in ("pass", "fail"), (out, err[-2000:])
        _SHARED["idx"] = idx
    return _SHARED["idx"]


def copy(src: Path, dst: Path) -> Path:
    return sh.copy_index(src, dst)
