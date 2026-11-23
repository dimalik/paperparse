from types import SimpleNamespace

import pytest
from paperparse.inline_overlay import _MATH_SPANS
from paperparse.model import Block, FontSummary, Provenance

import paperparse.inline_overlay as O


def blk(i, text, role="paragraph", order=None, page=0):
    return Block(id=f"p{page:03d}-b{i:03d}", page=page, bbox=(0, 0, 1, 1), role=role, text=text,
                 raw_lines=[text], line_ids=[], line_starts=[0], order=order,
                 font=FontSummary(name="f", size=10, bold=False, italic=False),
                 provenance=Provenance(source="text_layer"))


def doc(*blocks):
    return SimpleNamespace(blocks=list(blocks))


def run(blocks, texts, k=2, cats=None, strict=True):
    els = [{"cat": (cats[i] if cats else "text"), "text": t} for i, t in enumerate(texts)]
    items = O.evaluate_page(doc(*blocks), 0, els, _MATH_SPANS, k, strict=strict)
    O.resolve_overlaps(items)
    return items


def one(blocks, text, **kw):
    items = run(blocks, [text], **kw)
    assert len(items) == 1, items
    return items[0]


def test_accepted_and_range():
    b = blk(0, "for every x ≤ 3 we have y")
    it = one([b], r"for every $x \le 3$ we have y")
    assert it.cls == "accepted"
    assert b.text[it.start:it.end] == "x ≤ 3"
    assert it.block_id == b.id


def test_changed_digit_letter_sign_rejected():
    b = blk(0, "for every x ≤ 3 we have y")
    assert one([b], r"for every $x \le 4$ we have y").cls == "skeleton"
    assert one([b], r"for every $z \le 3$ we have y").cls == "skeleton"
    assert one([b], r"for every $x < 3$ we have y").cls == "ops"


def test_context_when_neighbour_word_differs():
    b = blk(0, "for every x ≤ 3 we have y")
    assert one([b], r"for evry $x \le 3$ we have y").cls == "context"
    assert one([b], r"for every $x \le 3$ wee have y").cls == "context"


def test_cross_block():
    b0 = blk(0, "the value a b", order=0)
    b1 = blk(1, "c d is fixed", order=1)
    assert one([b0, b1], r"the value $x$ is fixed").cls in ("cross_block",)


def test_empty():
    b = blk(0, "for every we have y")
    assert one([b], r"for every $x$ we have y").cls == "empty"


def test_unverifiable():
    b = blk(0, "for every ( ) we have y")
    assert one([b], r"for every $()$ we have y").cls == "unverifiable"


def test_shape():
    b = blk(0, "for every x we have y")
    assert one([b], r"for every $\hat{x$ we have y").cls == "shape"


def test_overlap():
    b = blk(0, "for every x y we have z")
    items = run([b], [r"for every $x$ $y$ we have z"])
    # both items have before = "for every", after = "we have": same range "x y" -> skeleton
    assert [i.cls for i in items] == ["skeleton", "skeleton"]
    # overlapping accepted ranges in one block -> both overlap; a disjoint one stays
    its = [O.Item(page=0, elem=0, pos=0, latex="x", cls="accepted", block_id="b", start=0, end=3),
           O.Item(page=0, elem=0, pos=0, latex="y", cls="accepted", block_id="b", start=2, end=5),
           O.Item(page=0, elem=0, pos=0, latex="z", cls="accepted", block_id="b", start=5, end=6),
           O.Item(page=0, elem=0, pos=0, latex="w", cls="accepted", block_id="c", start=0, end=3)]
    O.resolve_overlaps(its)
    assert [i.cls for i in its] == ["overlap", "overlap", "accepted", "accepted"]


def test_fewer_than_k_tokens_must_reach_block_edge():
    b = blk(0, "x is positive here")
    assert one([b], r"$x$ is positive here").cls == "accepted"
    b = blk(0, "so x is positive here")
    it = one([b], r"$x$ is positive here")
    assert it.cls == "skeleton"  # R reaches back to the block start: "so x"
    b = blk(0, "and so x is positive")
    assert one([b], r"so $x$ is positive").cls == "context"  # 1 token, not the block start
    b = blk(0, "so x is positive")
    assert one([b], r"so $x$ is positive").cls == "accepted"


def test_currency_dollar_not_an_item():
    b = blk(0, "it costs $5 and $10 per unit")
    assert run([b], ["it costs $5 and $10 per unit"]) == []


def test_display_and_furniture_give_no_items():
    b = blk(0, "the sum is shown here")
    assert run([b], ["the sum $$x+y$$ is shown here"]) == []
    assert run([b], [r"the sum $x$ is shown here"], cats=["page_header"]) == []
    assert run([b], [r"the sum $x$ is shown here"], cats=["table"]) == []


def test_paren_delimiters():
    b = blk(0, "where α is small")
    assert one([b], r"where \( \alpha \) is small", strict=False).cls == "accepted"


def test_greek_variant_accepted():
    b = blk(0, "with ϵ set to 0.1 here")
    it = one([b], r"with $\varepsilon$ set to 0.1 here")
    assert it.cls == "accepted"


def test_ineligible_role_not_aligned():
    b = blk(0, "for every x we have y", role="equation")
    assert one([b], r"for every $x$ we have y").cls == "context"


@pytest.mark.parametrize("ovs", [[], [(4, 9, r"x \le 3")], [(0, 3, "f"), (4, 9, "x")]])
def test_d5_round_trip(ovs):
    text = "for x ≤ 3 we have"
    assert O.invariant_ok(text, ovs)
    applied, spans = O.apply_overlays(text, ovs)
    assert O.revert(applied, spans, text) == text


def test_d5_on_evaluated_overlays():
    b = blk(0, "for every x ≤ 3 we have y and z = 2 too")
    items = run([b], [r"for every $x \le 3$ we have y and $z = 2$ too"])
    assert [i.cls for i in items] == ["accepted", "accepted"]
    ovs = [(i.start, i.end, i.latex) for i in items]
    assert O.invariant_ok(b.text, ovs)
    applied, _ = O.apply_overlays(b.text, ovs)
    assert applied == r"for every $x \le 3$ we have y and $z = 2$ too"


# ------------------------------------------------------------------ PKG-118 D1' / D3' / D4'

def test_pieces_peel_punctuation_keep_symbols():
    assert [t for t, _, _ in O.words("θ.")] == ["θ", "."]
    assert [t for t, _, _ in O.words("(f(x)),")] == ["(", "f(x", ")", ")", ","]
    assert [t for t, _, _ in O.words("x=y+1 $5 |a|")] == ["x=y+1", "$5", "|a|"]
    assert O.words("ab x.") == [("ab", 0, 2), ("x", 3, 4), (".", 4, 5)]
    assert O.words("...") == [(".", 0, 1), (".", 1, 2), (".", 2, 3)]
    # a hyphen piece squashes to nothing and is dropped
    assert [t for t, _, _ in O.words("- a")] == ["a"]


@pytest.mark.parametrize("p", [".", ",", ";", ")"])
def test_glued_punctuation_after_formula_accepted(p):
    pre = "(" if p == ")" else ""
    b = blk(0, f"the angle {pre}θ{p} we have y here")
    it = one([b], rf"the angle {pre}$\theta${p} we have y here")
    assert it.cls == "accepted", (it.cls, it.note)
    assert it.r == "θ" and b.text[it.start:it.end] == "θ"


def test_after_side_two_punct_one_word_not_enough():
    # after the item: ". , and" then the element ends; ours continues -> not at block edge
    b = blk(0, "the angle θ. , and so on")
    assert one([b], r"the angle $\theta$. , and").cls == "context"
    # the same run reaching our block's end is satisfied
    b = blk(0, "the angle θ. , and")
    assert one([b], r"the angle $\theta$. , and").cls == "accepted"


def test_punctuation_pieces_of_run_must_match():
    b = blk(0, "the angle θ; we have y")
    it = one([b], r"the angle $\theta$, we have y")
    assert it.cls == "context"


def test_bracket_pair_never_split():
    b = blk(0, "and so (f(x)) is the value")
    items = run([b], [r"and so ($f(x)$) is the value"])
    assert len(items) == 1
    it = items[0]
    assert not (it.cls == "accepted" and it.r == "f(x")
    assert it.cls in ("accepted", "brackets")
    if it.cls == "accepted":
        assert it.r == "f(x)"


def test_brackets_class():
    assert O.brackets_ok("f(x)") and O.brackets_ok("[a, (b)]") and O.brackets_ok("x")
    assert not O.brackets_ok("f(x") and not O.brackets_ok("x)") and not O.brackets_ok(")(")
    # reached through classify: our block has an unmatched open bracket inside R
    b = blk(0, "the map g(x we have y")
    assert one([b], r"the map $g(x)$ we have y").cls == "brackets"


def test_word_bearing():
    assert O.word_bearing("a") and O.word_bearing("θ") and O.word_bearing("2")
    assert not O.word_bearing(".") and not O.word_bearing("=") and not O.word_bearing("(")


def test_changed_digit_letter_sign_still_rejected_with_pieces():
    b = blk(0, "for every x ≤ 3, we have y.")
    assert one([b], r"for every $x \le 3$, we have y.").cls == "accepted"
    assert one([b], r"for every $x \le 4$, we have y.").cls == "skeleton"
    assert one([b], r"for every $z \le 3$, we have y.").cls == "skeleton"
    assert one([b], r"for every $x < 3$, we have y.").cls == "ops"


@pytest.mark.parametrize("text,ovs", [
    ("the angle θ. we", [(10, 11, r"\theta")]),          # ends inside a whitespace word
    ("so (f(x)) is", [(4, 8, "f(x)")]),                  # starts and ends inside one
    ("a θ, b φ; c", [(2, 3, r"\theta"), (7, 8, r"\phi")]),
])
def test_d5_round_trip_inside_whitespace_word(text, ovs):
    assert O.invariant_ok(text, ovs)
    applied, spans = O.apply_overlays(text, ovs)
    assert O.revert(applied, spans, text) == text


def test_d5_on_evaluated_glued_overlays():
    b = blk(0, "the angle θ, the value x. we have y")
    items = run([b], [r"the angle $\theta$, the value $x$. we have y"])
    assert [i.cls for i in items] == ["accepted", "accepted"]
    ovs = [(i.start, i.end, i.latex) for i in items]
    assert O.invariant_ok(b.text, ovs)
    applied, _ = O.apply_overlays(b.text, ovs)
    assert applied == r"the angle $\theta$, the value $x$. we have y"


# ------------------------------------------------------------------ PKG-116 (10a-1 V2 via classify)

@pytest.mark.parametrize("variants,cls", [(True, "accepted"), (False, "brackets")])
def test_ket_through_classify(variants, cls):
    b = blk(0, "the state |0⟩ is prepared here")
    els = [{"cat": "text", "text": r"the state $|0\rangle$ is prepared here"}]
    items = O.evaluate_page(doc(b), 0, els, _MATH_SPANS, 2, variants=variants)
    assert len(items) == 1 and items[0].cls == cls
    assert items[0].r == "|0⟩"


def test_math_spans_same_as_adapter_grammar():
    m = [x.group(3) or x.group(4) for x in _MATH_SPANS.finditer(
        r"a $x$ b \(y\) c $$z$$ d $5 and $10")]
    assert m == ["x", "y", None]


def test_paren_delimiters_strict_twin():
    # PKG-116 10b: twin of test_paren_delimiters; `\( \alpha \)` keeps its inner spaces,
    # so the string would break its `$...$` span (S0)
    b = blk(0, "where α is small")
    assert one([b], r"where \( \alpha \) is small").cls == "shape"
    assert one([b], r"where \(\alpha\) is small").cls == "accepted"


@pytest.mark.parametrize("latex,cls", [
    (r"\phantom{x}", "command"),       # C1
    ("x\\ %", "shape"),                # C2
    ("x‰", "number"),             # C3 (c)
    (r"\neg x", "negation"),           # C4
    ("x`", "shape"),                   # C5
])
def test_pkg125_residuals_through_evaluate_page(latex, cls):
    """PKG-125: each new rule reports its existing class through the stage's entry point;
    with strict=False (the phase-P guard) the same item is accepted."""
    b = blk(0, "for every x we have y")
    assert one([b], f"for every ${latex}$ we have y").cls == cls
    assert one([b], f"for every ${latex}$ we have y", strict=False).cls == "accepted"
    assert one([b], "for every $x$ we have y").cls == "accepted"


@pytest.mark.parametrize("word,latex,cls", [
    ("x", "￢x", "negation"),      # C6
    ("x", "x\\\\,", "shape"),          # C7 (a), with C7 (b)
    ("2", r"2\pi\,r", "command"),      # C8
])
def test_pkg125b_residuals_through_evaluate_page(word, latex, cls):
    """PKG-125b: C6-C8 report their classes through the stage's entry point; with
    strict=False (the phase-P guard) the same item is accepted."""
    b = blk(0, f"for every {word} we have y")
    assert one([b], f"for every ${latex}$ we have y").cls == cls
    assert one([b], f"for every ${latex}$ we have y", strict=False).cls == "accepted"
    assert one([b], f"for every ${word}$ we have y").cls == "accepted"


@pytest.mark.parametrize("latex", [
    "x&{}", "x#{}", "x~{}",            # C9
    "x^^{}", "x_{}_",                  # C10
    "x^{}^{}", "x^{}_{}^{}",           # C11
])
def test_pkg125c_ill_formed_latex_through_evaluate_page(latex):
    """PKG-125c: C9-C11 report `shape` through the stage's entry point; with strict=False
    (the phase-P guard) the same item is accepted."""
    b = blk(0, "for every x we have y")
    assert one([b], f"for every ${latex}$ we have y").cls == "shape"
    assert one([b], f"for every ${latex}$ we have y", strict=False).cls == "accepted"
    assert one([b], "for every $x^{}_{}$ we have y").cls == "accepted"


@pytest.mark.parametrize("latex", [
    "{x^{}^{}}", r"\mathrm{x_{}_{}}",  # C12
    r"x^\mathrm{}^{}", r"x^\hat{}^{}",  # C13
    "x^{}'", "x'^{}'",                   # C14
])
def test_pkg125d_nested_scripts_through_evaluate_page(latex):
    """PKG-125d: C12-C14 report `shape` through the stage's entry point; with strict=False
    (the phase-P guard) the same item is accepted."""
    b = blk(0, "for every x we have y")
    assert one([b], f"for every ${latex}$ we have y").cls == "shape"
    assert one([b], f"for every ${latex}$ we have y", strict=False).cls == "accepted"
    assert one([b], "for every $x'^{}$ we have y").cls == "accepted"
