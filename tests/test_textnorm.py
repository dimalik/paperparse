"""Tests for paperparse.textnorm (DESIGN §5.1, §5.2)."""

from __future__ import annotations

import random

import pytest

from paperparse.textnorm import (
    LIGATURES,
    JoinResult,
    build_lexicon,
    clean_line,
    clean_line_map,
    clean_line_spans,
    join_lines,
    norm_match,
    norm_match_map,
    norm_match_spans,
    squash,
    tokens,
)

# --------------------------------------------------------------------------
# clean_line
# --------------------------------------------------------------------------


def test_clean_line_acceptance() -> None:
    assert clean_line("efﬁcient  model­ ") == "efficient model"


@pytest.mark.parametrize(
    ("lig", "exp"),
    [("ﬀ", "ff"), ("ﬁ", "fi"), ("ﬂ", "fl"), ("ﬃ", "ffi"), ("ﬄ", "ffl"), ("ﬅ", "st"), ("ﬆ", "st")],
)
def test_clean_line_ligatures(lig: str, exp: str) -> None:
    assert clean_line(f"a{lig}b") == f"a{exp}b"


def test_clean_line_nothing_else_changes() -> None:
    s = "“Quoted” – Ünïcode ½ x² CamelCase —"
    assert clean_line(s) == s


def test_clean_line_nfc_and_whitespace() -> None:
    assert clean_line("  café \t\n bar baz  ") == "café bar baz"
    assert clean_line("") == ""
    assert clean_line(" \t\n") == ""


def test_clean_line_map_simple() -> None:
    out, m = clean_line_map(" eﬃ  x")
    assert out == "effi x"
    assert m == [1, 2, 2, 2, 3, 5]


def test_clean_line_map_combining_sequence_maps_to_base() -> None:
    out, m = clean_line_map("aéb")
    assert out == "aéb"
    assert m == [0, 1, 3]


def _rand_text(rng: random.Random, n: int) -> str:
    alphabet = list("abcXYZ019-.,") + list(LIGATURES) + [
        " ", "  ", "\t", "\n", " ", "­", "‐", "é", "½", "“", "ß",
    ]
    return "".join(rng.choice(alphabet) for _ in range(n))


def _expand_src(c: str) -> str:
    """What a single source char contributes before whitespace collapse."""
    if c == "­":
        return ""
    return LIGATURES.get(c, c)


def test_clean_line_map_property() -> None:
    rng = random.Random(1234)
    for _ in range(500):
        s = _rand_text(rng, rng.randint(0, 30))
        out, m = clean_line_map(s)
        assert len(out) == len(m)
        assert m == sorted(m)
        for i, j in enumerate(m):
            src = s[j]
            if out[i] == " ":
                assert src.isspace()
            elif src == "e" and s[j + 1 : j + 2] == "́":
                assert out[i] == "é"
            else:
                assert out[i] in _expand_src(src)


def test_tokens() -> None:
    assert tokens("  the ﬁrst\tline ") == ["the", "first", "line"]
    assert tokens("") == []


# --------------------------------------------------------------------------
# join_lines
# --------------------------------------------------------------------------


def test_join_dehyphenate_default() -> None:
    r = join_lines(["The trans-", "former model"])
    assert isinstance(r, JoinResult)
    assert r.text == "The transformer model"
    assert r.dehyph == [9]
    assert r.line_starts == [0, 9]


def test_join_keep_hyphen_with_lexicon() -> None:
    lex = {"self-attention", "uses", "layers"}
    r = join_lines(["uses self-", "attention layers"], lex)
    assert r.text == "uses self-attention layers"
    assert r.dehyph == []
    assert r.line_starts == [0, 10]


def test_join_remove_when_fused_form_also_in_lexicon() -> None:
    lex = {"self-attention", "selfattention"}
    r = join_lines(["uses self-", "attention layers"], lex)
    assert r.text == "uses selfattention layers"
    assert r.dehyph == [9]


def test_join_remove_when_compound_not_in_lexicon() -> None:
    r = join_lines(["the trans-", "former"], {"the"})
    assert r.text == "the transformer"
    assert r.dehyph == [9]


def test_join_keep_hyphen_before_compound_fragment() -> None:
    # attention.pdf abstract: "English-" / "to-German translation task".
    lines = ["the WMT 2014 English-", "to-German translation task"]
    lex = build_lexicon(lines)
    r = join_lines(lines, lex)
    assert r.text == "the WMT 2014 English-to-German translation task"
    assert r.dehyph == []
    assert r.line_starts == [0, 21]


def test_join_compound_fragment_joins_when_fused_head_attested() -> None:
    r = join_lines(["a trans-", "former-based model"], {"transformer", "a"})
    assert r.text == "a transformer-based model"
    assert r.dehyph == [7]


def test_join_genuine_split_word_still_joins_with_lexicon() -> None:
    r = join_lines(["the trans-", "former model"], {"transformer", "the", "model"})
    assert r.text == "the transformer model"
    assert r.dehyph == [9]


def test_join_lexicon_casefolded() -> None:
    r = join_lines(["Self-", "attention"], {"self-attention"})
    assert r.text == "Self-attention"


def test_join_multi_hyphen_left_token() -> None:
    r = join_lines(["state-of-the-", "art results"], {"state-of-the-art"})
    assert r.text == "state-of-the-art results"
    r2 = join_lines(["state-of-the-", "art results"])
    assert r2.text == "state-of-theart results"


def test_join_non_candidate_uppercase() -> None:
    r = join_lines(["state-of-the-", "Art results"])
    assert r.text == "state-of-the- Art results"
    assert r.dehyph == []


def test_join_non_candidate_digit_before_hyphen() -> None:
    r = join_lines(["pages 12-", "foo"])
    assert r.text == "pages 12- foo"


def test_join_u2010_hyphen() -> None:
    r = join_lines(["trans‐", "former"])
    assert r.text == "transformer"
    assert r.dehyph == [5]
    r2 = join_lines(["self‐", "attention"], {"self-attention"})
    assert r2.text == "self‐attention"


def test_join_plain_space() -> None:
    r = join_lines(["end of line", "next line"])
    assert r.text == "end of line next line"
    assert r.line_starts == [0, 12]
    assert r.char_map[11] is None
    assert r.char_map[12] == (1, 0)


def test_join_empty_lines() -> None:
    r = join_lines(["", "a", "  ", "b", ""])
    assert r.text == "a b"
    assert r.line_starts == [0, 0, 2, 2, 3]
    assert join_lines([]).text == ""
    assert join_lines(["", " "]).line_starts == [0, 0]


def test_join_empty_line_between_hyphen_candidate() -> None:
    r = join_lines(["trans-", "", "former"])
    assert r.text == "transformer"
    assert r.line_starts == [0, 5, 5]


def test_join_char_map_after_cleanup() -> None:
    r = join_lines(["  efﬁ-", "cient  x"])
    assert r.text == "efficient x"
    assert r.char_map[:4] == [(0, 2), (0, 3), (0, 4), (0, 4)]
    assert r.char_map[4] == (1, 0)


def test_join_char_map_property() -> None:
    rng = random.Random(99)
    for _ in range(300):
        lines = [_rand_text(rng, rng.randint(0, 15)) for _ in range(rng.randint(0, 5))]
        r = join_lines(lines)
        assert len(r.char_map) == len(r.text)
        assert len(r.line_starts) == len(lines)
        for i, e in enumerate(r.char_map):
            if e is None:
                assert r.text[i] == " "
                continue
            li, j = e
            src = lines[li][j]
            if r.text[i] == " ":
                assert src.isspace()
            elif src == "e" and lines[li][j + 1 : j + 2] == "́":
                assert r.text[i] == "é"
            else:
                assert r.text[i] in _expand_src(src)
        # each non-empty line's content begins at its line_start
        for li, raw in enumerate(lines):
            c = clean_line(raw)
            if c:
                st = r.line_starts[li]
                assert r.char_map[st] is not None and r.char_map[st][0] == li


def test_join_is_deterministic_rebuild() -> None:
    lines = ["We use multi-", "head attention", "and self-", "attention."]
    lex = build_lexicon(lines + ["self-attention is great"])
    a = join_lines(lines, lex)
    b = join_lines(lines, lex)
    assert a == b
    assert a.text == "We use multihead attention and self-attention."


# --------------------------------------------------------------------------
# build_lexicon
# --------------------------------------------------------------------------


def test_build_lexicon_acceptance() -> None:
    lex = build_lexicon(["uses self-", "attention and self-attention"])
    assert "self-attention" in lex
    assert "uses" in lex
    assert "and" in lex
    assert "attention" not in lex
    assert "self" not in lex


def test_build_lexicon_casefold_and_tokens() -> None:
    lex = build_lexicon(["The BERT-Base model, 2019 x_y ﬁne"])
    assert lex == {"the", "bert-base", "model", "x", "y", "fine"}


def test_build_lexicon_skips_empty_lines_between() -> None:
    lex = build_lexicon(["foo bar-", "", "baz qux"])
    assert lex == {"foo", "qux"}


# --------------------------------------------------------------------------
# norm_match / squash
# --------------------------------------------------------------------------


def test_squash_acceptance() -> None:
    assert squash("Multi-Head\n Atten- tion “x”") == squash('multihead attention "x"')


def test_norm_match_levels() -> None:
    s = "  The  “Quick” ﬁx — Ⅳ ,done "
    assert norm_match(s, "strict") == "The “Quick” fix — Ⅳ ,done"
    assert norm_match(s, "lenient") == 'the "quick" fix - iv,done'
    assert norm_match(s, "squash") == 'the"quick"fixiv,done'


def test_strict_does_not_casefold() -> None:
    assert norm_match("ABC", "strict") == "ABC"
    assert norm_match("ABC", "lenient") == "abc"


def test_lenient_quotes_and_dashes() -> None:
    assert norm_match("‘a’ ‚b′ “c” „d″", "lenient") == "'a' 'b' \"c\" \"d\""
    assert norm_match("a‐b‑c‒d–e—f−g", "lenient") == "a-b-c-d-e-f-g"


def test_lenient_space_before_punct() -> None:
    assert norm_match("word , next ; end .", "lenient") == "word, next; end."
    assert norm_match("a ( b )", "lenient") == "a ( b)"


def test_norm_match_bad_level() -> None:
    with pytest.raises(ValueError):
        norm_match("x", "nope")  # type: ignore[arg-type]


def test_norm_match_map_nfkc_expansion() -> None:
    out, m = norm_match_map("a½b", "lenient")
    assert out == "a1⁄2b"
    assert m == [0, 1, 1, 1, 2]
    out, m = norm_match_map("Straße", "lenient")
    assert out == "strasse"
    assert m == [0, 1, 2, 3, 4, 4, 5]


def test_norm_match_map_property() -> None:
    rng = random.Random(7)
    for level in ("strict", "lenient", "squash"):
        for _ in range(300):
            s = _rand_text(rng, rng.randint(0, 25))
            out, m = norm_match_map(s, level)  # type: ignore[arg-type]
            assert len(out) == len(m)
            assert out == norm_match(s, level)  # type: ignore[arg-type]
            assert all(0 <= j < len(s) for j in m)
            assert m == sorted(m)
            # each output char comes from its source char's lenient form
            for i, j in enumerate(m):
                if out[i] == " ":
                    assert s[j].isspace()
                else:
                    src = s[j : j + 2] if s[j : j + 2] == "é" else s[j]
                    assert out[i] in norm_match(_expand_src(src) or "­", "lenient") or out[i] in src


# --------------------------------------------------------------------------
# PKG-35: source intervals, soft hyphen at line end
# --------------------------------------------------------------------------

SHY = "\u00ad"
ACUTE = "\u0301"


def test_norm_match_spans_ligature_interval() -> None:
    out, sp = norm_match_spans("efﬁcient", "lenient")
    assert out == "efficient"
    # "f" (index 2) and "i" (index 3) both come from the ligature at source 2
    assert sp[2] == sp[3] == (2, 3)
    assert sp[0] == (0, 1) and sp[1] == (1, 2) and sp[4] == (3, 4)


def test_clean_line_spans_combining_sequence() -> None:
    out, sp = clean_line_spans("cafe" + ACUTE + "s")
    assert out == "cafés"
    assert sp == [(0, 1), (1, 2), (2, 3), (3, 5), (5, 6)]
    # the map keeps the producing char (the base)
    assert clean_line_map("cafe" + ACUTE + "s")[1] == [0, 1, 2, 3, 5]


def test_clean_line_spans_soft_hyphen_attached() -> None:
    out, sp = clean_line_spans("ab" + SHY + "c")
    assert out == "abc"
    assert sp == [(0, 1), (1, 2), (2, 4)]  # U+00AD joins the following char
    assert clean_line_map("ab" + SHY + "c")[1] == [0, 1, 3]  # producer unchanged
    out, sp = clean_line_spans("ab" + SHY)
    assert out == "ab" and sp == [(0, 1), (1, 3)]  # at the end: preceding char


def test_clean_line_spans_whitespace_run() -> None:
    out, sp = clean_line_spans("  a \t b  ")
    assert out == "a b"
    assert sp == [(2, 3), (3, 6), (6, 7)]  # stripped edges attach to nothing


def test_norm_match_spans_expansions() -> None:
    out, sp = norm_match_spans("a½b", "lenient")
    assert out == "a1⁄2b" and sp[1] == sp[2] == sp[3] == (1, 2)
    out, sp = norm_match_spans("Straße", "lenient")
    assert out == "strasse" and sp[4] == sp[5] == (4, 5)
    out, sp = norm_match_spans("self-attention", "squash")
    assert out == "selfattention" and sp[4] == (5, 6)  # deleted "-" attaches to nothing


def test_spans_property() -> None:
    rng = random.Random(3535)
    for level in ("strict", "lenient", "squash"):
        for _ in range(300):
            s = _rand_text(rng, rng.randint(0, 25)) + rng.choice(["", ACUTE, "e" + ACUTE])
            out, sp = norm_match_spans(s, level)  # type: ignore[arg-type]
            _, m = norm_match_map(s, level)  # type: ignore[arg-type]
            assert len(sp) == len(out) == len(m)
            for (a, b), p in zip(sp, m):
                assert 0 <= a <= p < b <= len(s)
            # intervals are ordered; overlapping neighbours (e.g. a ligature
            # whose last char composes with a following combining mark) form
            # one unit that grounding never splits
            for (a1, b1), (a2, b2) in zip(sp, sp[1:]):
                assert a1 <= a2 and b1 <= b2


def test_join_soft_hyphen_line_end() -> None:
    r = join_lines(["trans" + SHY, "former model"])
    assert r.text == "transformer model"
    assert r.dehyph == [5]
    assert r.line_starts == [0, 5]


def test_join_soft_hyphen_line_end_trailing_space_and_empty_line() -> None:
    r = join_lines(["trans" + SHY + "  ", "", "former"])
    assert r.text == "transformer" and r.dehyph == [5]
    # no following non-empty line: nothing to join
    r = join_lines(["trans" + SHY, ""])
    assert r.text == "trans" and r.dehyph == []


def test_join_soft_hyphen_inside_line_just_deleted() -> None:
    r = join_lines(["soft" + SHY + "hyphen inside", "next"])
    assert r.text == "softhyphen inside next"
    assert r.dehyph == []


def test_join_soft_hyphen_char_map_points_at_producer() -> None:
    lines = ["trans" + SHY, "former model"]
    r = join_lines(lines)
    lines2 = ["soft" + SHY + "hyphen inside", "next"]
    r2 = join_lines(lines2)
    for res, src in ((r, lines), (r2, lines2)):
        assert len(res.char_map) == len(res.text)
        for ch, ref in zip(res.text, res.char_map):
            if ref is None:
                assert ch == " "
            else:
                li, off = ref
                assert src[li][off] == ch


def test_build_lexicon_soft_hyphen_line_end() -> None:
    lex = build_lexicon(["the trans" + SHY, "former model"])
    assert "trans" not in lex and "former" not in lex and "transformer" not in lex
    assert {"the", "model"} <= lex
