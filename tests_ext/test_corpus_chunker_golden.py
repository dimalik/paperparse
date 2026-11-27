"""PKG-20261127-176: the five base kinds never change. ``snapshots/chunker_golden.json`` was taken from
``chunk_paper`` on main (6e50ba5) before the rich records: the fixture documents and the open-fold
bundles (``findbench/corpus/papers``, skipped when absent)."""

from __future__ import annotations

import glob
import hashlib
import json
import os
from pathlib import Path

import pytest

from corpus_helpers import make_doc
from lex_helpers import fixture_doc

from paperparse_ext.corpus.chunker import BASE_KINDS, ChunkConfig, RichConfig, chunk_paper

GOLDEN = json.loads((Path(__file__).parent / "snapshots" / "chunker_golden.json").read_text(encoding="utf-8"))
def _folds() -> Path | None:
    """``$PP_FOLD_PAPERS``, else ``paperparse-recovery/findbench/corpus/papers`` beside a directory above
    this checkout (the main checkout or a worktree inside it); None when absent."""
    env = os.environ.get("PP_FOLD_PAPERS")
    if env:
        return Path(env)
    for up in Path(__file__).resolve().parents:
        cand = up / "paperparse-recovery" / "findbench" / "corpus" / "papers"
        if cand.is_dir():
            return cand
    return None


FOLDS = _folds()


def _digest(chunks) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(json.dumps([c["chunk_id"], c["kind"], c["ordinal"], c["body"], c["header"], c["text_sha256"]],
                            ensure_ascii=False).encode() + b"\n")
    return h.hexdigest()


def _full(res) -> str:
    return hashlib.sha256(json.dumps(res, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _docs():
    yield "make_doc", make_doc(), GOLDEN["fixtures"]["make_doc"]
    for i in range(30):
        yield f"fixture_doc_{i}", fixture_doc(i), GOLDEN["fixtures"][f"fixture_doc_{i}"]


def _fold_docs():
    paths = sorted(glob.glob(str(FOLDS / "*" / "paper.json"))) if FOLDS else []
    if not paths:
        pytest.skip("open-fold bundles not on this machine")
    for p in paths:
        pid = Path(p).parent.name
        with open(p, encoding="utf-8") as f:
            yield pid, json.load(f), GOLDEN["folds"][pid]


@pytest.mark.parametrize("source", ["fixtures", "folds"])
def test_defaults_are_byte_identical_to_main(source):
    docs = list(_docs() if source == "fixtures" else _fold_docs())
    assert len(docs) == (31 if source == "fixtures" else len(GOLDEN["folds"]))
    for name, doc, gold in docs:
        res = chunk_paper(doc)
        assert len(res["chunks"]) == gold["n"] and _digest(res["chunks"]) == gold["sha256"], name
        assert _full(res) == gold["full_sha256"], name  # the whole result, not only the records
        assert _full(chunk_paper(doc, chunking=ChunkConfig(), rich=RichConfig.off())) == gold["full_sha256"], name


@pytest.mark.parametrize("source", ["fixtures", "folds"])
def test_rich_records_leave_base_records_identical(source):
    docs = list(_docs() if source == "fixtures" else _fold_docs())
    for name, doc, gold in docs:
        res = chunk_paper(doc, rich=RichConfig())
        base = [c for c in res["chunks"] if c["kind"] in BASE_KINDS]
        assert res["chunks"][:len(base)] == base, name  # new records only after the base ones
        assert len(base) == gold["n"] and _digest(base) == gold["sha256"], name
        plain = chunk_paper(doc)["chunks"]
        for a, b in zip(base, plain):  # only the new optional fields are added
            assert {k: v for k, v in a.items() if k not in ("context", "text_forms")} == b, name
        assert chunk_paper(doc, rich=RichConfig()) == res, name  # deterministic
