"""PKG-20261120-R4: pricing, image tokens, request builder, estimate, CLI estimate."""

from __future__ import annotations

from datetime import date

import pytest
from PIL import Image

from paperparse_ext.escalation import (
    BasedOn, EscalationRequest, ImageRef, NoValidPrice, UnknownModel, estimate, image_tokens,
    load_pricebook, price_for, requests_from_manifest, resolve,
)
from paperparse_ext.escalation.cli import main
from paperparse_ext.escalation.pricing import ImageTokenRule
from paperparse_ext.hardpages import flag, paper_dir, write_artifacts


@pytest.fixture(scope="module")
def book():
    return load_pricebook()


@pytest.fixture()
def pdir(synth_doc, synth_pdf, tmp_path):
    write_artifacts(synth_doc, synth_pdf, flag(synth_doc), tmp_path / "store")
    return paper_dir(tmp_path / "store", synth_doc.source.sha256)


def _req(images, text="", local=None, task="page_transcribe"):
    return EscalationRequest(
        request_id="r" * 24, source_sha256="s" * 64, item_id="page-001", target_id=None,
        task=task, prompt_version=f"escalate/{task}/v0", priority="normal",
        images=[ImageRef(path="/x.png", sha256="0" * 64, width_px=w, height_px=h)
                for w, h in images],
        text_layer=text, local_output=local if local is not None else {}, reasons=[],
        based_on=BasedOn(source_sha256="s" * 64, model_tag=None, config_hash="c",
                         local_output_sha256="0" * 64))


def test_image_tokens():
    assert image_tokens(ImageTokenRule(method="patch", patch=28), 1224, 1584) == 2508
    assert image_tokens(ImageTokenRule(method="patch", patch=32), 1224, 1584) == 1950
    t = image_tokens(ImageTokenRule(method="patch", patch=28, max_side_px=2576,
                                    max_tokens=4784), 2550, 3300)
    assert 4000 < t <= 4784
    assert image_tokens(ImageTokenRule(method="fixed", tokens=560), 5000, 5000) == 560


def test_cost_matches_research_figure(book):
    r = _req([(1224, 1584)], text="x" * 6000)
    est = estimate([r], "opus", mode="batch", on=date(2026, 11, 20), book=book)
    (re,) = est.requests
    assert re.input_tokens == 2508 + 1501 + 500 == 4509
    assert re.output_tokens == 3000
    assert re.cost_usd == pytest.approx(0.039018)
    assert est.total_usd == pytest.approx(0.039018)
    assert est.verified and (est.provider, est.model) == ("anthropic", "claude-opus-5-5")
    sync = estimate([r], "opus", mode="sync", on=date(2026, 11, 20), book=book)
    assert sync.total_usd == pytest.approx(2 * 0.039018)


def test_unverified_flag(book):
    est = estimate([_req([(100, 100)])], "astra", on=date(2026, 11, 20), book=book)
    assert est.verified is False


def test_price_windows_and_resolve(book):
    p, m = resolve(book, "argon")
    a = price_for(book, p, m, date(2026, 11, 30))
    assert (a.in_usd_per_mtok, a.out_usd_per_mtok) == (2, 10)
    b = price_for(book, p, m, date(2026, 12, 1))
    assert (b.in_usd_per_mtok, b.out_usd_per_mtok) == (4, 20)
    with pytest.raises(NoValidPrice, match="2027-01-01"):
        price_for(book, *resolve(book, "flash"), date(2027, 1, 1))
    assert resolve(book, "astra") == ("openai", "gpt-6.2-astra")
    assert resolve(book, "openai/gpt-6.2-sol") == ("openai", "gpt-6.2-sol")
    with pytest.raises(UnknownModel, match="opus"):
        resolve(book, "nope")
    with pytest.raises(UnknownModel):
        resolve(book, "openai/nope")


def test_overlapping_windows_fail(tmp_path):
    y = tmp_path / "p.yaml"
    y.write_text("""as_of: 2026-11-20
aliases: {}
entries:
  - {provider: x, model: m, in_usd_per_mtok: 1, out_usd_per_mtok: 1,
     batch_in_usd_per_mtok: null, batch_out_usd_per_mtok: null,
     image: {method: fixed, tokens: 1}, valid_to: 2026-12-01, verified: true}
  - {provider: x, model: m, in_usd_per_mtok: 2, out_usd_per_mtok: 2,
     batch_in_usd_per_mtok: null, batch_out_usd_per_mtok: null,
     image: {method: fixed, tokens: 1}, valid_from: 2026-12-01, verified: true}
""", encoding="utf-8")
    with pytest.raises(ValueError, match="overlapping"):
        load_pricebook(y)
    y.write_text(y.read_text().replace("valid_from: 2026-12-01", "valid_from: 2026-12-02"))
    bk = load_pricebook(y)
    with pytest.raises(ValueError, match="batch"):
        estimate([_req([(10, 10)])], "x/m", mode="batch", on=date(2026, 11, 1), book=bk)


def test_requests_from_manifest(pdir, synth_doc):
    reqs = requests_from_manifest(pdir)
    assert [r.task for r in reqs] == ["equation_latex", "table_grid", "page_transcribe"]
    assert [r.item_id for r in reqs] == ["eq-002", "tbl-01", "page-002"]
    assert [r.request_id for r in requests_from_manifest(pdir)] == [r.request_id for r in reqs]
    assert all(len(r.request_id) == 24 for r in reqs)
    eq, tbl, page = reqs
    assert eq.images[0].path == str((pdir / "crops/eq-002.png").resolve())
    assert page.images[0].path.endswith("pages/p002.png")
    with Image.open(page.images[0].path) as im:
        assert (page.images[0].width_px, page.images[0].height_px) == im.size
    assert tbl.reasons[:2] == ["tbl_inconsistent", "tbl_ungrounded"]
    assert "xref_count" in tbl.reasons
    assert tbl.local_output["id"] == "tbl-01"
    assert eq.text_layer == (pdir / "pages/p001.txt").read_text(encoding="utf-8")
    assert eq.based_on.source_sha256 == synth_doc.source.sha256
    assert eq.based_on.config_hash == synth_doc.pipeline.config_hash
    with_page = requests_from_manifest(pdir, include_page_for_crops=True)
    assert len(with_page[0].images) == 2 and with_page[0].images[0].path.endswith("p001.png")
    assert with_page[0].request_id != eq.request_id
    assert len(with_page[2].images) == 1
    high = requests_from_manifest(pdir, min_priority="high")
    assert [r.item_id for r in high] == ["tbl-01"]


def test_requests_without_images_raise(synth_doc, synth_pdf, tmp_path):
    write_artifacts(synth_doc, synth_pdf, flag(synth_doc), tmp_path / "s", images=False)
    with pytest.raises(ValueError, match="eq-002"):
        requests_from_manifest(paper_dir(tmp_path / "s", synth_doc.source.sha256))


def test_cli_estimate(pdir, capsys):
    before = sorted(p.as_posix() for p in pdir.rglob("*"))
    assert main(["estimate", str(pdir), "--date", "2026-11-20"]) == 0
    out = capsys.readouterr().out.splitlines()
    rows = out[1:]
    assert len(rows) == 5
    assert rows[0].startswith("anthropic/claude-opus-5-5")
    assert "unverified" in rows[2] and "astra" in rows[2]
    assert all("$" in r for r in rows)
    assert sorted(p.as_posix() for p in pdir.rglob("*")) == before


def test_cli_estimate_no_valid_price(pdir, capsys):
    assert main(["estimate", str(pdir), "--date", "2027-01-01", "--models", "flash,opus"]) == 0
    rows = capsys.readouterr().out.splitlines()[1:]
    assert "no valid price" in rows[0]
    assert "$" in rows[1]
