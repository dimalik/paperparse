"""Unit tests for paperparse.bench.manifest (PKG-20261116-09)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from paperparse.bench.manifest import (
    PAPERS_ROOT,
    ActiveEntry,
    Manifest,
    PaperEntry,
    active_entries,
    default_active_path,
    load_active,
    load_manifest,
    paper_dir,
    write_active,
)


def _entry(**kw):
    base = dict(paper_id="a2020-x", arxiv_id="2001.00001", expected_title="X", style="acl",
                columns=2, split="dev", tags=[], core=True)
    base.update(kw)
    return base


def _write(tmp_path: Path, papers: list[dict]) -> Path:
    p = tmp_path / "papers.yaml"
    p.write_text(yaml.safe_dump({"papers": papers}))
    return p


def test_real_manifest_loads_with_expected_counts():
    m = load_manifest()
    assert len(m.core) == 58  # PKG-20261117-64: +2 dev2; PKG-20261118-85: +2 dev2; PKG-20261118-90: +5 dev2; PKG-20261119-107: +12 shadow
    assert len(m.reserves) == 12
    assert sum(1 for p in m.core if p.split == "shadow") == 12  # fold C, no reserves
    assert not [r for r in m.reserves if r.split == "shadow"]
    assert sum(1 for p in m.core if p.split == "dev") == 12
    assert sum(1 for p in m.core if p.split == "dev2") == 18  # PKG-57 (9) + PKG-64 (2) + PKG-85 (2) + PKG-90 (5), no reserves
    assert not [r for r in m.reserves if r.split == "dev2"]
    assert sum(1 for p in m.core if p.split == "test") == 6
    assert sum(1 for p in m.core if p.split == "gen") == 10
    assert [r.paper_id for r in m.reserves if r.split == "gen"] == [
        "cheng2016-widedeep", "howard2017-mobilenets", "sellam2020-bleurt", "aad2012-higgs"]
    assert {p.style for p in m.papers if p.split == "gen"} >= {"revtex", "journal"}
    # test split has one paper per style present in test
    assert m.get("vaswani2017-attention").arxiv_id == "1706.03762"
    assert str(m.get("devlin2019-bert").venue_pdf_url) == "https://aclanthology.org/N19-1423.pdf"
    assert m.get("ren2015-fasterrcnn").venue_pdf_url is None
    assert [r.paper_id for r in m.reserves][:2] == ["lewis2020-rag", "kingma2014-vae"]


def test_load_from_explicit_path(tmp_path):
    m = load_manifest(_write(tmp_path, [_entry()]))
    assert isinstance(m, Manifest) and isinstance(m.papers[0], PaperEntry)


def test_duplicate_paper_id_rejected(tmp_path):
    p = _write(tmp_path, [_entry(), _entry(arxiv_id="2001.00002")])
    with pytest.raises(ValidationError, match="duplicate paper_id"):
        load_manifest(p)


def test_duplicate_arxiv_id_rejected(tmp_path):
    p = _write(tmp_path, [_entry(), _entry(paper_id="b2020-y")])
    with pytest.raises(ValidationError, match="duplicate arxiv_id"):
        load_manifest(p)


@pytest.mark.parametrize("field,value", [("style", "springer"), ("split", "train"), ("columns", 3)])
def test_unknown_enum_values_rejected(tmp_path, field, value):
    with pytest.raises(ValidationError):
        load_manifest(_write(tmp_path, [_entry(**{field: value})]))


def test_unknown_field_rejected(tmp_path):
    with pytest.raises(ValidationError):
        load_manifest(_write(tmp_path, [_entry(bogus=1)]))


def test_paper_dir():
    assert paper_dir("x2020-y") == PAPERS_ROOT / "x2020-y"
    assert paper_dir("x2020-y", "/tmp/r") == Path("/tmp/r/x2020-y")


# ---------------------------------------------------------------- PKG-20261116-33


def test_gen_split_and_new_styles_accepted(tmp_path):
    m = load_manifest(_write(tmp_path, [_entry(split="gen", style="revtex"),
                                        _entry(paper_id="b2020-y", arxiv_id="2001.00002",
                                               style="journal", arxiv_version=3)]))
    assert m.papers[0].split == "gen" and m.papers[1].arxiv_version == 3


def test_arxiv_version_must_be_positive(tmp_path):
    with pytest.raises(ValidationError):
        load_manifest(_write(tmp_path, [_entry(arxiv_version=0)]))


def test_active_set_roundtrip_and_fallback(tmp_path):
    mp = _write(tmp_path, [_entry(), _entry(paper_id="b2020-y", arxiv_id="2001.00002",
                                            split="test"),
                           _entry(paper_id="r2020-z", arxiv_id="2001.00003", core=False)])
    # no active.yaml: the core entries with their own splits
    assert default_active_path(mp) == tmp_path / "active.yaml"
    assert [(e.paper_id, e.split, e.substituted_for) for e in active_entries(mp)] == [
        ("a2020-x", "dev", None), ("b2020-y", "test", None)]
    entries = [ActiveEntry(paper_id="a2020-x", split="dev"),
               ActiveEntry(paper_id="r2020-z", split="test", substituted_for="b2020-y")]
    write_active(tmp_path / "active.yaml", entries)
    assert load_active(tmp_path / "active.yaml") == entries
    assert active_entries(mp) == entries


def test_active_set_rejects_unknown_and_duplicate_papers(tmp_path):
    mp = _write(tmp_path, [_entry()])
    (tmp_path / "active.yaml").write_text(yaml.safe_dump(
        {"papers": [{"paper_id": "zz2020-q", "split": "dev", "substituted_for": None}]}))
    with pytest.raises(ValueError, match="not in the manifest"):
        active_entries(mp)
    (tmp_path / "active.yaml").write_text(yaml.safe_dump({"papers": [
        {"paper_id": "a2020-x", "split": "dev"}, {"paper_id": "a2020-x", "split": "test"}]}))
    with pytest.raises(ValidationError, match="duplicate"):
        load_active(tmp_path / "active.yaml")
