"""PKG-20261127-180: probes — M3SciQA and CiteME papers present in the corpus (counts only)."""

from __future__ import annotations

import sets_helpers as sh

from paperparse_ext.findbench import set_probe


def test_probe_counts(tmp_path_factory, tmp_path):
    c = sh.corpus(sh.shared_index(tmp_path_factory))
    p = set_probe.count(c, sh.FIXTURES)
    assert p["m3sciqa"]["in_corpus_by_arxiv"] == 1 and p["m3sciqa"]["in_corpus_by_title"] == 1
    assert p["citeme"]["in_corpus_by_arxiv"] == 2  # target URLs of 2405.00006 and 2405.00007v2
    assert p["citeme"]["in_corpus_by_title"] == 1  # the twin title is ambiguous: not counted
    assert set_probe.count(c, tmp_path) == {"m3sciqa": {"present": False}, "citeme": {"present": False}}
