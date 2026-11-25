"""Chandra pipeline: HTML rendering, native parsing, client/cache, text-layer check, repair."""

from __future__ import annotations

import json
from collections import Counter

import pytest
from chandra_helpers import div, make_pdf
from PIL import Image

from paperparse_ext.chandra import htmlmd
from paperparse_ext.chandra.ocr import (ChandraClient, PageCache, Settings, detect_repeat_token,
                                        parse_native, scale_to_fit)
from paperparse_ext.chandra.textcheck import (TextLayer, Word, check_block, diacritic_words_differ,
                                              fold, norm, page_alphabet, repair_html)


# ---------------------------------------------------------------- htmlmd
def test_markdown_inline_math_bold_italic():
    md = htmlmd.to_markdown("<p>Let <math>x_i</math> be <b>bold</b> and <i>it</i>.</p>")
    assert md == "Let $x_i$ be **bold** and *it*."


def test_markdown_display_math_and_list_bullets():
    md = htmlmd.to_markdown('<p>see</p><math display="block">a=b</math><ul><li>• one</li><li>• two</li></ul>')
    assert "$$\na=b\n$$" in md
    assert "- one\n- two" in md and "•" not in md


def test_table_pipe_without_spans_and_html_with_spans():
    simple = "<table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>2</td></tr></table>"
    assert htmlmd.table_markdown(simple).splitlines()[:2] == ["| a | b |", "|---|---|"]
    spanned = '<table><tr><th colspan="2">h</th></tr><tr><td style="x">1</td><td>2</td></tr></table>'
    out = htmlmd.table_markdown(spanned)
    assert out.startswith("<table>") and 'colspan="2"' in out and "style" not in out


def test_to_text_strips_links_markup_code_and_images():
    t = htmlmd.to_text('<p><img alt="document icon"/> <b>Bold</b> <a href="http://x.org">x.org</a> '
                       "<code>ldcg</code></p>")
    assert t == "Bold x.org ldcg"


# ---------------------------------------------------------------- ocr
def test_parse_native_scales_bbox_to_points_and_skips_blank():
    native = div("Text", (100, 200, 500, 300), "<p>hi</p>") + div("Blank-Page", (0, 0, 1000, 1000), "")
    ch = parse_native(native, 612.0, 792.0)
    assert len(ch) == 1 and ch[0].label == "Text"
    assert ch[0].bbox == [61.2, 158.4, 306.0, 237.6]


def test_scale_to_fit_grid_and_pixel_cap():
    img = scale_to_fit(Image.new("RGB", (2550, 3300)))
    w, h = img.size
    assert w % 28 == 0 and h % 28 == 0 and w * h <= 3072 * 2048


def test_detect_repeat_token():
    assert detect_repeat_token("abc " + "la" * 200)
    assert not detect_repeat_token("A normal sentence that does not repeat itself at the end.")


def test_cache_key_depends_on_page_and_settings(tmp_path):
    c = PageCache(tmp_path)
    s = Settings()
    assert c.key("sha", 0, s) != c.key("sha", 1, s)
    assert c.key("sha", 0, s) != c.key("sha", 0, Settings(dpi=200))
    assert c.key("sha", 0, s) != c.key("sha", 0, Settings(serving="bf16"))
    c.put("sha", 3, s, {"native": "x"})
    assert c.get("sha", 3, s)["native"] == "x" and c.get("sha", 4, s) is None


def test_client_retries_repeats_then_caches(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [[(50, 50, "Hello")]], size=(200, 200))
    calls = []
    good = div("Text", (0, 0, 500, 100), "<p>Hello</p>")

    def post(body):
        calls.append(body)
        raw = "x" + "ab" * 300 if len(calls) == 1 else good
        return {"choices": [{"message": {"content": raw}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 10}}

    cli = ChandraClient(Settings(), PageCache(tmp_path / "c"), post=post)
    r = cli.page(pdf, "sha1", 0)
    assert r.retries == 1 and r.chunks[0].html == "<p>Hello</p>" and not r.cached
    assert calls[1]["temperature"] == pytest.approx(0.2) and calls[1]["top_p"] == 0.95
    r2 = cli.page(pdf, "sha1", 0)
    assert r2.cached and len(calls) == 2


# ---------------------------------------------------------------- textcheck
def test_norm_and_fold():
    assert norm("“Hi” — $\\alpha_{i}$ ﬁ") == '"hi" - αi fi'
    assert fold("iżżewwiġħa Ħ") == "izzewwigha H"


def test_repair_restores_dropped_accents_outside_maths():
    alpha = Counter("żżżġġġħħħ")
    html, rep = repair_html("<p>izzewwigha <math>izzewwigha</math> hajja</p>", "iżżewwiġha ħajja", alpha)
    assert html == "<p>iżżewwiġha <math>izzewwigha</math> ħajja</p>"
    assert {(r["from"], r["to"]) for r in rep} == {("izzewwigha", "iżżewwiġha"), ("hajja", "ħajja")}


def test_repair_never_touches_words_chandra_already_accented():
    # broken text-layer encodings (Polish ą extracted as à) must not overwrite Chandra
    html, rep = repair_html("<p>osobową</p>", "osobowà osobowà osobowà", Counter("ààà"))
    assert html == "<p>osobową</p>" and rep == []


def test_repair_needs_letter_in_page_alphabet():
    html, rep = repair_html("<p>we have that</p>", "we havẽ that", Counter("ẽ"))
    assert rep == [] and "have" in html


def test_diacritic_flag_ignores_short_maths_glyphs():
    assert not diacritic_words_differ("prediction y hat", "prediction ŷ hat")
    assert diacritic_words_differ("Lukasz Kaiser", "Łukasz Kaiser")


def _words(text: str) -> list[Word]:
    return [Word(10 * i, 0, 10 * i + 8, 8, w, 0, 0) for i, w in enumerate(text.split())]


def test_check_block_flags_low_match_and_bbox_offset_and_maths():
    chk, _ = check_block("A completely different sentence here", "<p>x</p>",
                         _words("Nothing in common with the layer text at all"))
    assert "low_match" in chk.flags
    chk, _ = check_block("the quick brown fox jumps over the lazy dog", "<p>x</p>", _words("unrelated words"),
                         page_norm=norm("intro the quick brown fox jumps over the lazy dog outro"))
    assert chk.flags == ["bbox_offset"]
    chk, _ = check_block("Let the function $\\mathcal{F}(\\mathbf{x}) := \\mathcal{H}(\\mathbf{x}) - \\mathbf{x}$ "
                         "denote the residual mapping learned by stacked layers", "<p>x</p>",
                         _words("Let the function F(x) := H(x) − x denote the residual mapping learned by stacked layers"))
    assert "low_match" not in chk.flags


def test_check_block_without_textlayer_is_informational():
    chk, html = check_block("text", "<p>text</p>", None)
    assert chk.flags == ["no_textlayer"] and html == "<p>text</p>"


def test_textlayer_assign_prefers_smallest_containing_bbox():
    tl = TextLayer([Word(10, 10, 20, 20, "inner", 0, 0), Word(90, 90, 99, 99, "outer", 0, 1)], 100, 0)
    big, small = [0, 0, 100, 100], [5, 5, 30, 30]
    a = tl.assign([big, small])
    assert [w.text for w in a[0]] == ["outer"] and [w.text for w in a[1]] == ["inner"]


def test_textlayer_from_page_joins_hyphenated_lines(tmp_path):
    pdf = make_pdf(tmp_path / "h.pdf", [[(50, 50, "recog-"), (50, 62, "nition works")]])
    import pymupdf
    with pymupdf.open(pdf) as d:
        tl = TextLayer.from_page(d[0])
    assert tl.text_in([0, 0, 1000, 1000]) == "recognition works"
    assert json.dumps(tl.usable) == "false"   # < 50 characters on the page


# ---------------------------------------------------------------- short words, capitals, both spellings
def test_two_letter_word_repaired_through_other_case():
    alpha = Counter({"Ħ": 1, "ħ": 5})   # capital Ħ alone is below the threshold of 3
    html, rep = repair_html("<p>Ha nibda</p>", "Ħa nibda", alpha)
    assert html == "<p>Ħa nibda</p>" and rep == [{"from": "Ha", "to": "Ħa", "count": 1}]
    chk, html = check_block("Ha nibda billi nsemmi naqra", "<p>Ha nibda billi nsemmi naqra</p>",
                            _words("Ħa nibda billi nsemmi naqra"), alphabet=alpha)
    assert html == "<p>Ħa nibda billi nsemmi naqra</p>" and "diacritics_repaired" in chk.flags


def test_two_letter_maths_glyph_not_flagged_without_alphabet():
    assert not diacritic_words_differ("the value yi here", "the value ŷi here")
    assert not diacritic_words_differ("the value yi here", "the value ŷi here", Counter({"ŷ": 1}))
    assert diacritic_words_differ("Ha nibda", "Ħa nibda", Counter({"ħ": 3}))


def test_word_printed_in_both_spellings_not_replaced():
    html, rep = repair_html("<p>Ha and Ha</p>", "Ħa and Ha", Counter({"ħ": 9}))
    assert html == "<p>Ha and Ha</p>" and rep == []


def test_all_caps_heading_repaired():
    alpha = page_alphabet(_words("INTRODUCCIÓN acción canción función"))   # Ó once, ó three times
    chk, html = check_block("INTRODUCCION", "<h2>INTRODUCCION</h2>", _words("INTRODUCCIÓN"), alphabet=alpha)
    assert html == "<h2>INTRODUCCIÓN</h2>" and "diacritics_repaired" in chk.flags
