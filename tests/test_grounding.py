"""Tests for paperparse.grounding (DESIGN §5.3)."""

from __future__ import annotations

import random
import time

import pytest

from paperparse.grounding import Grounded, find_all, ground, ground_all
from paperparse.textnorm import norm_match

# --------------------------------------------------------------------------
# ground
# --------------------------------------------------------------------------


def test_ground_email_fuzzy() -> None:
    src = "mail lukaszkaiser@google.com now"
    g = ground("lukaszaiser@google.com", src)
    assert g is not None
    assert g.text == "lukaszkaiser@google.com"
    assert g.exact is False
    assert g.score >= 0.92
    assert src[g.start : g.end] == g.text


def test_ground_digit_rule() -> None:
    assert ground("published in 2018", "published in 2017") is None


def test_ground_unrelated() -> None:
    assert ground("totally unrelated words", "the quick brown fox") is None


@pytest.mark.parametrize("cand", ["", "  ", "\n\t", "­"])
def test_ground_empty_candidate(cand: str) -> None:
    assert ground(cand, "some source text") is None


def test_ground_empty_source() -> None:
    assert ground("x", "") is None


def test_ground_exact_normalized() -> None:
    src = "Attention Is All You Need. In NeurIPS, 2017."
    g = ground("attention is all  you need", src)
    assert g == Grounded(0, 25, "Attention Is All You Need", 1.0, True)


def test_ground_exact_first_occurrence() -> None:
    src = "foo bar foo bar"
    g = ground("bar", src)
    assert g is not None and (g.start, g.end, g.exact) == (4, 7, True)


def test_ground_exact_through_ligature_and_quotes() -> None:
    src = "the “eﬃcient” model"
    g = ground('"efficient"', src)
    assert g is not None and g.exact
    assert g.text == "“eﬃcient”"


def test_ground_exact_through_linebreak_and_hyphen_squash() -> None:
    src = "multi-\nhead attention"
    assert ground("multihead attention", src) is None or not ground(
        "multihead attention", src
    ).exact
    g = ground("multihead attention", src, level="squash")
    assert g is not None and g.exact and g.text == src


def test_ground_returns_source_text_not_candidate() -> None:
    src = "Vaswani, A., Shazeer, N. Attention is all you need."
    g = ground("Atention is all you need", src)
    assert g is not None
    assert g.text == src[g.start : g.end]
    assert "Attention" in g.text
    assert not g.exact


def test_ground_expands_to_whitespace_tokens() -> None:
    src = "see https://github.com/tensorflow/tensor2tensor for code"
    g = ground("github.com/tensorflow/tensor2tensr", src)
    assert g is not None
    assert g.text == "https://github.com/tensorflow/tensor2tensor"


def test_ground_digit_rule_on_fuzzy() -> None:
    src = "BLEU of 28.4 on WMT 2014 English-German"
    assert ground("BLEU of 28.4 on WMT 2014", src) is not None
    assert ground("BLEU of 28.5 on WMT 2014", src) is None
    assert ground("BLEU of 28.4 on WMT 2015", src) is None


def test_ground_candidate_longer_than_source() -> None:
    assert ground("Attention is all you need. NeurIPS 2017 proceedings", "Attention") is None
    g = ground("Attention is all you need", "Attention is all you ned")
    assert g is not None and not g.exact and g.text == "Attention is all you ned"


def test_ground_min_score() -> None:
    src = "the transformer architecture"
    assert ground("transfomer", src, min_score=0.99) is None
    g = ground("transfomer", src, min_score=0.8)
    assert g is not None and g.text == "transformer"


def test_ground_strict_level_case_sensitive() -> None:
    assert ground("Transformer", "the transformer", level="strict", min_score=0.99) is None
    g = ground("Transformer", "the transformer")
    assert g is not None and g.exact and g.text == "transformer"


def test_ground_all() -> None:
    src = "Ashish Vaswani, Noam Shazeer and Niki Parmar"
    res = ground_all(["Noam Shazeer", "Vaswani, Noam Shazer", "Geoffrey Hinton", ""], src)
    assert res[0] is not None and res[0].text == "Noam Shazeer" and res[0].exact
    assert res[1] is not None and res[1].text == "Vaswani, Noam Shazeer" and not res[1].exact
    assert res[2] is None and res[3] is None
    assert ground_all([], src) == []


def test_ground_short_candidate_single_deletion_needs_lower_threshold() -> None:
    # partial_ratio scores windows of the candidate's length, so one missing
    # char in a 10-char candidate scores 0.90 (< default 0.92).
    src = "Ashish Vaswani, Noam Shazeer and Niki Parmar"
    assert ground("Niki Parmr", src) is None
    g = ground("Niki Parmr", src, min_score=0.85)
    assert g is not None and g.text in ("Niki Parmar", "Parmar")


def test_ground_all_passes_kwargs() -> None:
    res = ground_all(["Transformer"], "the transformer", level="strict", min_score=0.99)
    assert res == [None]


def test_ground_performance() -> None:
    rng = random.Random(0)
    words = ["attention", "model", "layer", "the", "of", "encoder", "decoder", "we", "show"]
    src = " ".join(rng.choice(words) for _ in range(900))[:5000]
    cands = ["encoder decoder attentoin model layer", "a quite different sentence here", src[2000:2080]]
    for c in cands:  # warm-up
        ground(c, src)
    t0 = time.perf_counter()
    n = 0
    for _ in range(5):
        for c in cands:
            ground(c, src)
            n += 1
    per_call = (time.perf_counter() - t0) / n
    assert per_call < 0.05  # target < 20 ms typical; generous bound for CI noise


# --------------------------------------------------------------------------
# find_all
# --------------------------------------------------------------------------


def test_find_all_basic() -> None:
    hay = "The Model and the  MODEL, the model."
    spans = find_all("the model", hay)
    assert [hay[s:e] for s, e in spans] == ["The Model", "the  MODEL", "the model"]


def test_find_all_non_overlapping() -> None:
    # inside-word occurrences: only visible with boundary=False
    assert find_all("aa", "aaaa", boundary=False) == [(0, 2), (2, 4)]
    assert find_all("aba", "ababa", boundary=False) == [(0, 3)]
    assert find_all("aa", "aaaa") == []
    assert find_all("aa", "aa aa") == [(0, 2), (3, 5)]


def test_find_all_empty_needle() -> None:
    assert find_all("", "abc") == []
    assert find_all("  ", "abc") == []
    assert find_all("x", "") == []


def test_find_all_ligature_boundaries() -> None:
    hay = "eﬃcient ﬁ"
    assert find_all("efficient", hay) == [(0, 7)]
    # needle that would split the ﬃ expansion is not reported
    assert find_all("fic", hay) == []


def test_find_all_levels() -> None:
    hay = "multi-\nhead and Multi Head"
    # squash-form search is inherently inside-word: boundary=False
    assert find_all("multihead", hay, level="squash", boundary=False) == [(0, 11), (16, 26)]
    assert find_all("multihead", hay, level="lenient") == []
    assert find_all("Multi Head", hay, level="strict") == [(16, 26)]


def test_find_all_property() -> None:
    rng = random.Random(42)
    alphabet = list("abAB -.,") + ["ﬁ", "ß", "“", "”", "–", "\n", "­", "½"]
    for level in ("strict", "lenient", "squash"):
        for _ in range(400):
            hay = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 30)))
            if hay and rng.random() < 0.7:
                a = rng.randrange(len(hay))
                needle = hay[a : a + rng.randint(1, 6)]
            else:
                needle = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 4)))
            nn = norm_match(needle, level)  # type: ignore[arg-type]
            spans = find_all(needle, hay, level)  # type: ignore[arg-type]
            prev_end = -1
            for s, e in spans:
                assert 0 <= s < e <= len(hay)
                assert s >= prev_end  # non-overlapping, increasing
                prev_end = e
                assert norm_match(hay[s:e], level) == nn  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# PKG-35: boundary-clean exact matches, full source spans
# --------------------------------------------------------------------------

SHY = "­"
ACUTE = "́"


def test_ground_not_inside_number() -> None:
    assert ground("2017", "published 20171 copies") is None
    g = ground("2017", "In NIPS, 2017.")
    assert g is not None and g.exact and g.text == "2017" and g.start == 9


def test_ground_not_inside_word_picks_standalone() -> None:
    src = "Linear layers by Li et al."
    g = ground("Li", src)
    assert g is not None and g.exact and g.text == "Li"
    assert g.start == src.index("Li ", 1) == 17


def test_ground_li_not_in_linear_layers() -> None:
    # neither exact nor fuzzy (the fuzzy window "li" would end mid-word)
    assert ground("Li", "Linear layers") is None


def test_ground_net_not_in_resnet() -> None:
    assert ground("net", "ResNet") is None
    assert ground("Net", "the ResNet model") is None


def test_ground_punctuation_is_boundary() -> None:
    g = ground("attention", "self-attention is used")
    assert g is not None and g.exact and g.text == "attention" and g.start == 5
    # documented: "28" grounds in "28.4" (callers needing whole numbers use word atoms)
    g = ground("28", "score 28.4")
    assert g is not None and g.exact and g.text == "28"


def test_ground_composed_char_full_span() -> None:
    src = "a cafe" + ACUTE + " here"
    g = ground("café", src)
    assert g is not None and g.exact
    assert g.text == "cafe" + ACUTE and len(g.text) == 5
    assert (g.start, g.end) == (2, 7)


def test_ground_e_is_not_composed_e() -> None:
    for src in ("café", "cafe" + ACUTE):
        for level in ("strict", "lenient"):
            assert ground("e", src, level=level) is None  # type: ignore[arg-type]


def test_ground_cafe_not_in_cafes() -> None:
    assert ground("café", "cafe" + ACUTE + "s") is None
    assert ground("café", "cafés") is None
    assert find_all("café", "cafe" + ACUTE + "s") == []


def test_ground_li_not_across_soft_hyphen() -> None:
    assert ground("Li", "Li" + SHY + "near") is None
    assert find_all("Li", "Li" + SHY + "near") == []


def test_ground_fuzzy_one_char_typo_whole_word_still_grounds() -> None:
    src = "we use the transformer model here"
    g = ground("the transformr model", src)  # one deletion
    assert g is not None and not g.exact and g.text == "the transformer model"
    g = ground("the transfnrmer model", src)  # one substitution
    assert g is not None and not g.exact and g.text == "the transformer model"
    g = ground("transfomer", "the transformer architecture", min_score=0.85)
    assert g is not None and g.text == "transformer"


def test_ground_fuzzy_mid_word_score_is_snapped_word_score() -> None:
    g = ground("architecture", "the transformer architectures")
    # not exact (inside "architectures"); the fuzzy hit reports the
    # whole-word ratio, not the 1.0 substring score
    assert g is not None and not g.exact and g.text == "architectures"
    assert g.score < 1.0


def test_find_all_boundary_default_and_off() -> None:
    hay = "ResNet and net"
    assert find_all("net", hay) == [(11, 14)]
    assert find_all("net", hay, boundary=False) == [(3, 6), (11, 14)]


def test_find_all_span_covers_soft_hyphen_and_marks() -> None:
    hay = "x tran" + SHY + "sformer and re" + ACUTE + "sume" + ACUTE + " y"
    (s, e), = find_all("transformer", hay)
    assert hay[s:e] == "tran" + SHY + "sformer"
    (s, e), = find_all("résumé", hay)
    assert hay[s:e] == "re" + ACUTE + "sume" + ACUTE


def test_exact_results_renormalize_to_needle_property() -> None:
    rng = random.Random(35)
    alphabet = list("abcAB12 .,-") + [
        ACUTE, "̣", "e" + ACUTE, "ﬁ", "ﬃ", SHY, " ", "  ", "\n", "é", "ß", "½",
    ]
    checked = 0
    for _ in range(500):
        src = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 30)))
        a = rng.randrange(len(src))
        b = rng.randint(a + 1, min(len(src), a + 8))
        needle = src[a:b]
        for level in ("strict", "lenient"):
            n = norm_match(needle, level)  # type: ignore[arg-type]
            if not n:
                continue
            g = ground(needle, src, level=level)  # type: ignore[arg-type]
            if g is not None and g.exact:
                assert g.text == src[g.start : g.end]
                assert norm_match(g.text, level) == n  # type: ignore[arg-type]
                checked += 1
            for s, e in find_all(needle, src, level):  # type: ignore[arg-type]
                assert norm_match(src[s:e], level) == n  # type: ignore[arg-type]
                checked += 1
            for s, e in find_all(needle, src, level, boundary=False):  # type: ignore[arg-type]
                assert norm_match(src[s:e], level) == n  # type: ignore[arg-type]
    assert checked > 200
