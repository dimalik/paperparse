"""PKG-20261120-R3: write_artifacts / manifest / CLI on the synthetic factory files."""

from __future__ import annotations

import io
import json
import shutil

import pytest
from ext_factories import make_document, make_pdf
from PIL import Image

from paperparse_ext.hardpages import (
    flag, is_stale, load_manifest, paper_dir, write_artifacts,
)
from paperparse_ext.hardpages.cli import main


@pytest.fixture()
def out(tmp_path):
    return tmp_path / "store"


def _write(doc, pdf, out, **kw):
    return write_artifacts(doc, pdf, flag(doc), out, **kw)


def _files(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def test_layout(synth_doc, synth_pdf, out):
    m = _write(synth_doc, synth_pdf, out)
    root = paper_dir(out, synth_doc.source.sha256)
    assert root == out / synth_doc.source.sha256[:16]
    assert _files(root) == [
        "crops/eq-002.png", "crops/tbl-01.png",
        "local/eq-002.json", "local/page-002.json", "local/tbl-01.json",
        "manifest.json",
        "pages/p001.png", "pages/p001.txt", "pages/p002.png", "pages/p002.txt",
    ]
    for png in root.rglob("*.png"):
        with Image.open(png) as im:
            im.load()
            assert max(im.size) <= 2576
    assert [p.page for p in m.pages] == [1, 2]
    for p in m.pages:
        assert p.dpi == 200
        assert max(p.width_px, p.height_px) <= 2576
        assert (p.width_px, p.height_px) == (1700, 2200)
    by = {it.item_id: it for it in m.items}
    assert by["eq-002"].crop == "crops/eq-002.png"
    assert by["page-002"].crop is None
    assert by["tbl-01"].local_output == "local/tbl-01.json"
    eq = next(e for e in synth_doc.equations if e.id == "eq-002")
    got = json.loads((root / "local/eq-002.json").read_text(encoding="utf-8"))
    assert got == json.loads(json.dumps(eq.model_dump(mode="json")))
    page = json.loads((root / "local/page-002.json").read_text(encoding="utf-8"))
    assert page["equation_ids"] == ["eq-003"] and page["table_ids"] == []
    assert [d["code"] for d in page["diagnostics"]] == ["page_layout_fallback"]
    txt = (root / "pages/p001.txt").read_text(encoding="utf-8")
    assert "[p001-b004 equation]" in txt
    assert txt.startswith("[p001-b000 heading]\n2 Method\n\n")
    assert m.source_path == synth_doc.source.path
    assert m.model_tag == synth_doc.pipeline.model_tag
    assert m.config_hash == synth_doc.pipeline.config_hash
    # image hashes match the files
    import hashlib
    for p in m.pages:
        assert hashlib.sha256((root / p.image).read_bytes()).hexdigest() == p.image_sha256


def test_deterministic(synth_doc, synth_pdf, out):
    _write(synth_doc, synth_pdf, out)
    root = paper_dir(out, synth_doc.source.sha256)
    first = (root / "manifest.json").read_bytes()
    _write(synth_doc, synth_pdf, out)
    assert (root / "manifest.json").read_bytes() == first


def test_no_images(synth_doc, synth_pdf, out):
    m = _write(synth_doc, synth_pdf, out, images=False)
    root = paper_dir(out, synth_doc.source.sha256)
    assert not list(root.rglob("*.png"))
    for p in m.pages:
        assert (p.image, p.dpi, p.width_px, p.height_px, p.image_sha256) == (None,) * 5
    for it in m.items:
        assert it.crop is None and it.crop_sha256 is None
    assert (root / "pages/p001.txt").is_file()
    assert len(list((root / "local").glob("*.json"))) == 3


def test_sha_mismatch(synth_doc, synth_pdf, out, tmp_path):
    other = tmp_path / "other.pdf"
    shutil.copy(synth_pdf, other)
    with open(other, "ab") as f:
        f.write(b"\n% changed\n")
    with pytest.raises(ValueError):
        _write(synth_doc, other, out)
    m = _write(synth_doc, other, out, allow_sha_mismatch=True, images=False)
    assert m.source_sha256 == synth_doc.source.sha256


def test_stale_cleanup(synth_pdf, out, tmp_path):
    (out / "sibling").mkdir(parents=True)
    keep = out / "sibling" / "keep.json"
    keep.write_text("{}", encoding="utf-8")
    _write(make_document(synth_pdf, hard=True), synth_pdf, out)
    easy = make_document(synth_pdf, hard=False)
    m = _write(easy, synth_pdf, out)
    assert m.items == [] and m.pages == []
    root = paper_dir(out, easy.source.sha256)
    assert _files(root) == ["manifest.json"]
    assert keep.is_file()


def test_empty_document_manifest(synth_pdf, out):
    easy = make_document(synth_pdf, hard=False)
    m = _write(easy, synth_pdf, out)
    assert load_manifest(paper_dir(out, easy.source.sha256)) == m


def test_load_and_stale(synth_doc, synth_pdf, out):
    m = _write(synth_doc, synth_pdf, out)
    loaded = load_manifest(paper_dir(out, synth_doc.source.sha256))
    assert loaded == m
    assert not is_stale(loaded, synth_doc)
    changed = synth_doc.model_copy(deep=True)
    changed.pipeline.config_hash = "ffffffffffff"
    assert is_stale(loaded, changed)
    changed = synth_doc.model_copy(deep=True)
    changed.pipeline.model_tag = "other"
    assert is_stale(loaded, changed)


def test_unclippable_crop_is_none(synth_pdf, out):
    doc = make_document(synth_pdf, hard=False).model_copy(deep=True)
    e = doc.equations[0]
    e.validated = False
    e.bbox = (2000.0, 2000.0, 2100.0, 2100.0)  # off the page
    m = _write(doc, synth_pdf, out)
    (it,) = m.items
    assert it.bbox is not None and it.crop is None


def test_cli(synth_doc, synth_pdf, out, tmp_path, capsys):
    dj = tmp_path / "document.json"
    synth_doc.to_json(dj)
    assert main([str(dj), str(synth_pdf), "--out", str(out)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0] == "eq-002  normal  eq_unvalidated,eq_low_score,eq_diag:equation_unvalidated"
    assert lines[1] == "tbl-01  high  tbl_inconsistent,tbl_ungrounded"
    assert lines[2] == "page-002  normal  page_diag:page_layout_fallback"
    assert lines[-1] == f"3 items on 2 pages -> {paper_dir(out, synth_doc.source.sha256)}"


def test_cli_no_images(synth_doc, synth_pdf, out, tmp_path, capsys):
    dj = tmp_path / "document.json"
    synth_doc.to_json(dj)
    assert main([str(dj), str(synth_pdf), "--out", str(out), "--no-images"]) == 0
    assert not list(out.rglob("*.png"))


def test_cli_errors(synth_doc, synth_pdf, out, tmp_path, capsys):
    other = make_pdf(tmp_path / "x" / "other.pdf")
    with open(other, "ab") as f:
        f.write(b"\n% changed\n")
    dj = tmp_path / "document.json"
    synth_doc.to_json(dj)
    assert main([str(dj), str(other), "--out", str(out)]) == 2
    err = capsys.readouterr().err.strip()
    assert err.startswith("error:") and len(err.splitlines()) == 1
    assert main([str(dj), str(other), "--out", str(out), "--allow-sha-mismatch",
                 "--no-images"]) == 0
    assert main([str(tmp_path / "missing.json"), str(synth_pdf), "--out", str(out)]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert main([str(bad), str(synth_pdf), "--out", str(out)]) == 2
