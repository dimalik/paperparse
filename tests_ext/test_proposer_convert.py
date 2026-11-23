"""PKG-116: proposal records from native page output (`paperparse_ext.proposer`).

The expected elements below were produced by the unmodified PKG-114 adapter
(`adapt.page_elements(rec, "chandra_html", ...)`, projected to (cat, text or "")) on these
invented page records, and are pinned here so that the test needs no file outside the repo.
The same equality on the 555 fold pages is checked by the PKG-116 port-check script.
"""

from __future__ import annotations

import json

import pytest

from paperparse_ext.proposer import MANIFEST_FIELDS, convert_document, manifest_from_card
from paperparse_ext.proposer.convert import main, proposal_elements
from paperparse_ext.proposer.frontends import math_delims, page_elements

RECS = [
    {"chunks": [
        {"label": "Page-Header", "content": "<p>Journal 2026</p>"},
        {"label": "Section-Header", "content": "<h2>2 Method &amp; <i>Model</i></h2>"},
        {"label": "Text", "content": "<p>For every <math>x \\le 3</math> we have <math>y_{i}</math>, and <b>bold</b> text.<br>Next line costs $5.</p>"},
        {"label": "Equation-Block", "content": "<math display=\"block\">E = mc^{2} \\tag{1}</math>"},
        {"label": "Table", "content": "<p>Table 1: Results</p><table><tr><th>a</th><td>1</td></tr></table>"},
        {"label": "Image", "content": "<img alt=\"a chart\"/>"},
        {"label": "Caption", "content": "<p>Figure 2: The map <math>g(x)</math>.</p>"},
        {"label": "Footnote", "content": "<p><sup>1</sup> See <a href=\"u\">here</a>.</p>"},
        {"label": "List-Group", "content": "<ul><li>first <math>\\alpha</math></li><li>second</li></ul>"},
        {"label": "Blank-Page", "content": ""},
        {"label": "Weird-Label", "content": "<p>kept as text &lt;ok&gt;</p>"},
        {"label": "Bibliography", "content": "<p>[1] A. Author. Title. 2020.</p>"},
        {"label": "Code-Block", "content": "<pre>x = 1</pre>"},
    ], "image_size": [1000, 1400]},
    {"chunks": [{"label": "Text", "content": "<p>Ket <math>|0\\rangle</math> and <math display=\"block\">a+b</math> end.</p>"},
                {"label": "Equation-Block", "content": "<p>no math tag</p>"},
                {"label": "Table", "content": "<table><tr><td>x</td></tr>"}]},
    {"chunks": []},
]

EXPECTED = [
    [("page_header", "Journal 2026"),
     ("heading", "2 Method & Model"),
     ("text", "For every $x \\le 3$ we have $y_{i}$, and bold text.\nNext line costs $5."),
     ("formula", ""),
     ("table", ""),
     ("text", "Table 1: Results"),
     ("picture", ""),
     ("caption", "Figure 2: The map $g(x)$."),
     ("footnote", "1 See here."),
     ("list_item", "first $\\alpha$\nsecond"),
     ("text", "kept as text <ok>"),
     ("reference", "[1] A. Author. Title. 2020."),
     ("code", "x = 1")],
    [("text", "Ket $|0\\rangle$ and\n$$a+b$$\nend."),
     ("formula", ""),
     ("table", "")],
    [],
]

MATH_DELIMS = [  # adapt.math_delims on the same strings
    ("a $x$ b", "a x b"),
    ("cost $5 and $$y$$", "cost \\$5 and y"),
    (r"\(z\) [l](u) <b>t</b> &amp; \*", "z l t & "),
    (r"x $a\$b$ y", "x a\\\\$b y"),
    ("$$\nA\n$$ t", "\nA\n t"),
]

CARD = {"key": "ocr-x", "display_name": "OCR X",
        "components": [{"hf_repo": "org/ocr-x", "revision": "f" * 40}],
        "license": [{"name": "Some Licence", "url": "https://example.org/L", "sha256": "a" * 64}],
        "output": {"front_end": "chandra_html"}}


@pytest.mark.parametrize("i", range(len(RECS)))
def test_chandra_elements_equal_the_reference_adapter(i):
    got = [(e["cat"], e["text"]) for e in proposal_elements(RECS[i], "chandra_html")]
    assert got == EXPECTED[i]


@pytest.mark.parametrize("s,want", MATH_DELIMS)
def test_math_delims_equal_the_reference_adapter(s, want):
    assert math_delims(s) == want


def test_error_and_missing_records_give_nothing():
    assert page_elements(None, "chandra_html") == []
    assert page_elements({"error": "timeout", "chunks": RECS[0]["chunks"]}, "chandra_html") == []
    with pytest.raises(ValueError):
        page_elements(RECS[0], "dots_layout")  # only chandra is ported


def test_manifest_from_card():
    m = manifest_from_card(CARD)
    assert tuple(m) == MANIFEST_FIELDS
    assert m == {"model": "ocr-x", "display_name": "OCR X", "source": "org/ocr-x",
                 "revision": "f" * 40, "license_name": "Some Licence",
                 "license_url": "https://example.org/L", "license_sha256": "a" * 64}


def _raw(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for i, r in enumerate(RECS):
        (raw / f"p{i:04d}.json").write_text(json.dumps(r), encoding="utf-8")
    (raw / "p0003.json").write_text(json.dumps({"error": "boom"}), encoding="utf-8")
    (raw / "notes.txt").write_text("ignored", encoding="utf-8")
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF-1.4 invented")
    return raw, pdf


def test_convert_document_writes_records_and_manifest(tmp_path):
    import hashlib
    raw, pdf = _raw(tmp_path)
    counts = convert_document(raw, pdf, CARD, tmp_path / "props")
    assert counts == {"pages_written": 3, "error_records": 1, "elements": 16, "stale_removed": 0}
    d = tmp_path / "props" / hashlib.sha256(pdf.read_bytes()).hexdigest() / "ocr-x"
    assert sorted(p.name for p in d.iterdir()) == \
        ["manifest.json", "p0000.json", "p0001.json", "p0002.json"]
    for i in range(3):
        rec = json.loads((d / f"p{i:04d}.json").read_text(encoding="utf-8"))
        assert rec["model"] == "ocr-x" and rec["revision"] == "f" * 40 and rec["page"] == i
        assert [(e["cat"], e["text"]) for e in rec["elements"]] == EXPECTED[i]
        assert all(set(e) == {"cat", "text"} for e in rec["elements"])
    assert json.loads((d / "manifest.json").read_text(encoding="utf-8")) == manifest_from_card(CARD)


def test_convert_cli(tmp_path, capsys):
    import yaml
    raw, pdf = _raw(tmp_path)
    card = tmp_path / "card.yaml"
    card.write_text(yaml.safe_dump(CARD), encoding="utf-8")
    assert main(["--card", str(card), "--out", str(tmp_path / "o"),
                 "--doc", str(raw), str(pdf), "--doc", str(raw), str(pdf)]) == 0
    assert json.loads(capsys.readouterr().out) == {"documents": 2, "elements": 32,
                                                   "error_records": 2, "pages_written": 6,
                                                   "stale_removed": 0}


def test_converted_record_is_read_by_the_stage(tmp_path):
    """The record format written here is the one `stages.inline_math.load_page` reads."""
    from paperparse.stages.inline_math import load_manifest, load_page
    raw, pdf = _raw(tmp_path)
    convert_document(raw, pdf, CARD, tmp_path / "p")
    (d,) = list((tmp_path / "p").iterdir())
    root = d / "ocr-x"
    assert [(e["cat"], e["text"]) for e in load_page(root, 0)] == EXPECTED[0]
    assert load_page(root, 0, "ocr-x", "f" * 40) is not None
    assert load_page(root, 0, "ocr-x", "0" * 40) is None and load_page(root, 0, "y") is None
    assert load_page(root, 3) is None
    assert load_manifest(root, "ocr-x")["license_url"] == "https://example.org/L"


def test_reconversion_removes_stale_pages(tmp_path):
    import hashlib
    raw, pdf = _raw(tmp_path)
    convert_document(raw, pdf, CARD, tmp_path / "p")
    # the new run: page 1 is now an error record, page 2 is gone, another revision
    (raw / "p0001.json").write_text(json.dumps({"error": "x"}), encoding="utf-8")
    (raw / "p0002.json").unlink()
    card = {**CARD, "components": [{"hf_repo": "org/ocr-x", "revision": "e" * 40}]}
    counts = convert_document(raw, pdf, card, tmp_path / "p")
    assert counts["pages_written"] == 1 and counts["stale_removed"] == 2
    d = tmp_path / "p" / hashlib.sha256(pdf.read_bytes()).hexdigest() / "ocr-x"
    assert sorted(x.name for x in d.iterdir()) == ["manifest.json", "p0000.json"]
    assert json.loads((d / "p0000.json").read_text())["revision"] == "e" * 40
    assert json.loads((d / "manifest.json").read_text())["revision"] == "e" * 40


def test_failed_reconversion_keeps_the_earlier_output(tmp_path):
    import hashlib
    raw, pdf = _raw(tmp_path)
    convert_document(raw, pdf, CARD, tmp_path / "p")
    d = tmp_path / "p" / hashlib.sha256(pdf.read_bytes()).hexdigest() / "ocr-x"
    before = {x.name: x.read_bytes() for x in d.iterdir()}
    (raw / "p0002.json").write_text("{broken", encoding="utf-8")  # read after p0000, p0001
    card = {**CARD, "components": [{"hf_repo": "org/ocr-x", "revision": "e" * 40}]}
    with pytest.raises(ValueError):
        convert_document(raw, pdf, card, tmp_path / "p")
    assert {x.name: x.read_bytes() for x in d.iterdir()} == before
    assert sorted(x.name for x in d.parent.iterdir()) == ["ocr-x"]  # no staging left


def test_failed_move_into_place_restores_the_earlier_output(tmp_path, monkeypatch):
    # PKG-132 (review finding 5): the second rename (staging -> output) fails after the
    # first (output -> backup) succeeded; the backup is moved back and the error re-raised
    import hashlib
    from pathlib import Path
    raw, pdf = _raw(tmp_path)
    convert_document(raw, pdf, CARD, tmp_path / "p")
    d = tmp_path / "p" / hashlib.sha256(pdf.read_bytes()).hexdigest() / "ocr-x"
    before = {x.name: x.read_bytes() for x in d.iterdir()}
    real = Path.rename
    calls = []

    def rename(self, target):
        calls.append((self.name, Path(target).name))
        if len(calls) == 2:
            raise OSError("injected")
        return real(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    card = {**CARD, "components": [{"hf_repo": "org/ocr-x", "revision": "e" * 40}]}
    with pytest.raises(OSError, match="injected"):
        convert_document(raw, pdf, card, tmp_path / "p")
    monkeypatch.undo()
    assert calls[0][0] == "ocr-x" and calls[1][1] == "ocr-x" and calls[2][1] == "ocr-x"
    assert {x.name: x.read_bytes() for x in d.iterdir()} == before
    assert sorted(x.name for x in d.parent.iterdir()) == ["ocr-x"]  # no backup, no staging


@pytest.mark.parametrize("change", [
    {"license": []},
    {"license": [{"name": "L", "url": " "}]},
    {"key": ""},
    {"display_name": 3},
])
def test_card_without_a_usable_manifest_writes_nothing(tmp_path, change):
    import hashlib
    raw, pdf = _raw(tmp_path)
    convert_document(raw, pdf, CARD, tmp_path / "p")
    d = tmp_path / "p" / hashlib.sha256(pdf.read_bytes()).hexdigest() / "ocr-x"
    before = {x.name: x.read_bytes() for x in d.iterdir()}
    with pytest.raises(ValueError):
        convert_document(raw, pdf, {**CARD, **change}, tmp_path / "p")
    assert {x.name: x.read_bytes() for x in d.iterdir()} == before
    assert sorted(x.name for x in d.parent.iterdir()) == ["ocr-x"]
