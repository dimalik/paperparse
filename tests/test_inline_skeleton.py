from collections import Counter

from paperparse.inline_skeleton import braces_balanced, skeleton_latex, skeleton_text


def same(r, l):
    a, b = skeleton_text(r), skeleton_latex(l)
    return a.alnum == b.alnum and a.ops == b.ops


def test_letters_digits_case_kept():
    assert skeleton_text("x2 + Y").alnum == Counter({"x": 1, "2": 1, "Y": 1})
    assert skeleton_latex("x^2 + Y").alnum == Counter({"x": 1, "2": 1, "Y": 1})
    assert skeleton_text("X").alnum != skeleton_latex("x").alnum


def test_nfkd_math_italic_and_superscripts():
    assert same("𝑥² = 𝑦", "x^{2} = y")


def test_greek_glyph_variants():
    for a, b in [("ε", "ϵ"), ("φ", "ϕ"), ("θ", "ϑ"), ("ρ", "ϱ"), ("π", "ϖ"), ("σ", "ς"),
                 ("κ", "ϰ")]:
        assert skeleton_text(a).alnum == skeleton_text(b).alnum
    assert same("ϵ", r"\varepsilon") and same("ε", r"\epsilon") and same("ε", r"\varepsilon")
    assert same("ϕ", r"\phi") and same("φ", r"\varphi")
    assert same("𝛼", r"\alpha")
    assert not same("Γ", r"\gamma")
    assert same("Γ", r"\Gamma")


def test_function_names_letters():
    assert same("log p(x)", r"\log p(x)")
    assert same("max", r"\max")


def test_other_command_dropped_argument_kept():
    s = skeleton_latex(r"\mathbf{x}_i + \hat{y}")
    assert s.alnum == Counter({"x": 1, "i": 1, "y": 1})
    assert s.cmd_dropped == 2
    assert same("softmax(z)", r"\mathrm{softmax}(z)")
    assert same("softmax(z)", r"\text{softmax}(z)")


def test_ell():
    assert same("ℓ", r"\ell")


def test_ops_two_way():
    assert same("a ≤ b", r"a \le b") and same("a ≤ b", r"a \leq b")
    assert same("a − b", "a - b") and same("a - b", "a - b")
    assert same("x ∈ R", r"x \in R")
    assert same("a ≠ b", r"a \neq b")  # NFKD would split ≠; the table goes first
    assert same("n → ∞", r"n \to \infty") and same("n → ∞", r"n \rightarrow \infty")
    assert not same("a < b", r"a \le b")
    assert not same("a = b", r"a + b")


def test_tilde_is_space_in_latex():
    assert skeleton_latex("a~b").ops == Counter()
    assert skeleton_text("~5").ops == Counter({"sim": 1})


def test_sign_unchecked_counted():
    s = skeleton_text("(a, b)")
    assert s.sign_unchecked == 3
    assert s.alnum == Counter({"a": 1, "b": 1})


def test_braces():
    assert braces_balanced(r"\frac{a}{b}")
    assert not braces_balanced(r"\frac{a}{b")
    assert not braces_balanced("a}{")
    assert braces_balanced(r"\{a")


# ------------------------------------------------------------------ PKG-118 D4'

def test_slanted_and_double_le_ge():
    assert same("a ⩽ b", r"a \le b") and same("a ≦ b", r"a \leq b")
    assert same("a ≤ b", r"a \leqslant b") and same("a ≤ b", r"a \leqq b")
    assert same("a ⩾ b", r"a \ge b") and same("a ≧ b", r"a \geq b")
    assert same("a ≥ b", r"a \geqslant b") and same("a ≥ b", r"a \geqq b")
    assert not same("a ⩽ b", r"a \ge b")


def test_ne_as_stroke_and_equals():
    s1 = skeleton_text("k̸=i")
    s2 = skeleton_text("g ≠ 0")
    assert s1.ops == Counter({"ne": 1}) and s2.ops == Counter({"ne": 1})
    assert same("k̸=i", r"k \neq i") and same("g≠ 0", r"g \ne 0")
    assert same("a ̸= b", r"a \not= b") and same("a ≠ b", r"a \not = b")
    assert skeleton_text("a = b").ops == Counter({"eq": 1})
    assert skeleton_latex(r"a \not= b").ops == Counter({"ne": 1})
    assert not same("a ̸= b", r"a = b")
    # a lone stroke not next to "=" gives nothing
    assert skeleton_text("a̸b").ops == Counter()


# ------------------------------------------------------------------ PKG-116 (port + 10a-1)

import pytest  # noqa: E402

from paperparse.bench.score import latex_tokens as bench_latex_tokens  # noqa: E402
from paperparse.inline_overlay import guard  # noqa: E402
from paperparse.inline_skeleton import latex_tokens  # noqa: E402


@pytest.mark.parametrize("s", [r"\left( x \right)", r"\text{a} \operatorname{b}", r"a\,b\;c\!d",
                               r"\frac{1}{2}", "x^{2}_i", r"\{ \% \_", "", "  ", r"\mathbf{v}\cdot w"])
def test_latex_tokens_equal_to_the_scorer(s):
    assert latex_tokens(s) == bench_latex_tokens(s)


def test_v1_stroke_space_equals():
    # the text layer writes ≠ as <letter> U+0338, a space, then "="
    assert guard("g̸ = 0", r"g \neq 0", True)[0] == "accepted"
    assert guard("g̸ = 0", r"g \neq 0", False)[0] == "ops"
    assert guard("g̸ = 0", "g = 0", True)[0] == "ops"
    assert guard("g̸ = 0", "g = 0", False, strict=False)[0] == "accepted"
    assert guard("g̸ = 0", "g = 0", False)[0] == "negation"  # 10b S4
    for v in (True, False):
        # the letter carrying the stroke still counts
        assert skeleton_text("k̸ = i", v).alnum == Counter({"k": 1, "i": 1})
        # a stroke directly after "=" is a `ne` in both readings
        assert skeleton_text("a ≠ b", v).ops == Counter({"ne": 1})
        # a stroke not followed by "=" is unchanged
        assert skeleton_text("a̸ b", v).ops == Counter()


def test_v1_each_equals_used_once():
    assert skeleton_text("a̸ = = b", True).ops == Counter({"ne": 1, "eq": 1})
    assert skeleton_text("a̸ ≠ b", True).ops == Counter({"ne": 1})
    assert skeleton_text("a̸  \t= b = c", True).ops == Counter({"ne": 1, "eq": 1})
    assert skeleton_text("a̸  \t= b = c", False).ops == Counter({"eq": 2})


@pytest.mark.parametrize("r,ok_10a,ok_118", [
    ("|0⟩", True, False),
    ("⟨0|", True, False),
    ("⟨a|b⟩", True, True),
    ("|ϕ⟩= U|ψ⟩", True, False),
    ("x⟩", False, False),
    ("⟨x", False, False),
    ("|a⟩ b⟩", False, False),
])
def test_v2_angle_brackets(r, ok_10a, ok_118):
    from paperparse.inline_overlay import brackets_ok
    assert brackets_ok(r, True) is ok_10a
    assert brackets_ok(r, False) is ok_118


def test_v2_other_brackets_unchanged():
    from paperparse.inline_overlay import brackets_ok
    for v in (True, False):
        assert brackets_ok("f(x)", v) and not brackets_ok("f(x", v) and not brackets_ok(")(", v)
    # with V2 the angle opener no longer balances a ")" of C (without V2, Ps / Pe do)
    assert not brackets_ok("⟨a|b)", True) and brackets_ok("⟨a|b)", False)
    # the other angle forms of 10a-1
    assert brackets_ok("〈a〉", True) and brackets_ok("〈a〉", True)
    assert brackets_ok("∣a⟩", True) and not brackets_ok("∣a⟩", False)


def test_v3_increment_is_delta():
    assert guard("∆x", r"\Delta x", True)[0] == "accepted"
    assert guard("∆x", r"\Delta x", False)[0] == "skeleton"
    assert guard("∆x", "x", True)[0] == "skeleton"
    assert guard("∆x", "x", False)[0] == "accepted"
    # the Greek capital itself is unchanged
    for v in (True, False):
        assert guard("Δx", r"\Delta x", v)[0] == "accepted"


def test_guard_order_of_classes():
    assert guard("", "x")[0] == "empty"
    assert guard("f(x", "f(x)")[0] == "brackets"
    assert guard("( )", "()")[0] == "unverifiable"
    assert guard("x", r"\hat{x")[0] == "shape"
    assert guard("x", "x$")[0] == "shape"
    assert guard("x", "x\ny")[0] == "shape"
    assert guard("x", "y")[0] == "skeleton"
    assert guard("x = 1", "x + 1")[0] == "ops"
    assert guard("x = 1", "x=1")[0] == "accepted"


# ------------------------------------------------------------------ PKG-116 amendment 10b (S0-S5)

from paperparse.inline_skeleton import (  # noqa: E402
    ALLOW_CMD,
    ALLOW_ESC,
    FUNC_CMD,
    GREEK_CMD,
    LETTER_CMD,
    NEG_CMD,
    OPS_TEX,
    TWO_D_CMD,
    is_command,
)

STRICT_CASES = [
    # S1 charset
    ("x", "x\\text{ привет мир ١٢}", "charset"),
    ("x", "x中文", "charset"),
    ("x", "x١٢", "charset"),
    ("ħω", r"\omega", "charset"),
    ("xˆ", r"\hat{x}", "accepted"),
    # S2 command
    ("x", r"x\hbar", "command"),
    ("x", r"x\aleph", "command"),
    ("x", r"x\LaTeX", "command"),
    ("x", r"\mathbf{x}", "accepted"),
    ("a ≪ b", r"a \ll b", "accepted"),
    # S3 number
    ("1.5", "15", "number"),
    ("p = 0.05", "p = 0.50", "number"),
    ("1,000", "1000", "number"),
    ("n = 3", r"n = 3\%", "number"),
    ("E21", "E_1^2", "number"),
    ("1.5", "1.5", "accepted"),
    ("(1, 2)", "(1,2)", "accepted"),
    ("n = 3%", r"n = 3\%", "accepted"),
    ("x2", "x^{2}", "accepted"),
    ("102", "10^2", "accepted"),
    # S4 negation
    ("x ∉ S", r"x \in S", "negation"),
    ("a ≮ b", "a < b", "negation"),
    ("g̸ = 0", r"g \neq 0", "accepted"),
    ("a ≠ b", r"a \ne b", "accepted"),
    # S5 order
    ("x<y", "y<x", "order"),
    ("a−b", "b-a", "order"),
    ("x<y", "x<y", "accepted"),
    ("|ϕ⟩= U|ψ⟩", r"|\phi\rangle = U|\psi\rangle", "accepted"),
    ("O(n log n)", r"\mathcal{O}(n \log n)", "accepted"),
    ("ba", "a_b", "accepted"),
    # S0 shape (an even backslash run: S2 refused it, since PKG-125b C7 (a) S0 does first)
    ("y", "y\\", "shape"),
    ("x", " x ", "shape"),
    ("x", "x ", "shape"),
    ("y", "y\\\\", "shape"),
]


@pytest.mark.parametrize("r,latex,cls", STRICT_CASES)
def test_strict_rules(r, latex, cls):
    assert guard(r, latex)[0] == cls
    assert guard(r, latex, strict=True)[0] == cls
    # every pair is accepted by the phase-P guard: S0-S5 only ever reject
    assert guard(r, latex, strict=False)[0] == "accepted"


def test_not_eq_stays_ops():
    for strict in (True, False):
        assert guard("a ≠ b", "a = b", strict=strict)[0] == "ops"


REJECT_ONLY_PAIRS = [
    ("x", "y"), ("x = 1", "x + 1"), ("f(x", "f(x)"), ("( )", "()"), ("x", r"\hat{x"),
    ("", "x"), ("a ≠ b", "a = b"), ("x ≤ 3", r"x \le 4"), ("α", r"\beta"), ("x", "x$"),
    ("1.5", "15"), ("x", r"x\hbar"), ("x<y", "y<x"), ("|0⟩", r"|0\rangle"), ("x⟩", "x"),
]


@pytest.mark.parametrize("r,latex", REJECT_ONLY_PAIRS)
def test_strict_is_reject_only(r, latex):
    loose = guard(r, latex, strict=False)[0]
    if loose != "accepted":
        assert guard(r, latex, strict=True)[0] == loose


def test_allow_cmd_entries_are_commands_outside_the_other_tables():
    others = set(GREEK_CMD) | set(LETTER_CMD) | set(FUNC_CMD) | set(OPS_TEX) | set(NEG_CMD)
    for t in ALLOW_CMD | NEG_CMD | TWO_D_CMD:
        assert is_command(t), t
    assert TWO_D_CMD <= ALLOW_CMD
    assert not (ALLOW_CMD & others), sorted(ALLOW_CMD & others)
    assert all(len(t) == 2 and t[0] == "\\" for t in ALLOW_ESC)


# ------------------------------------------------------------------ PKG-125 residuals C1-C5

from paperparse.inline_skeleton import _raw_shape_fails, strict_fails  # noqa: E402

# (R, L, class under strict=True); every pair is `accepted` under strict=False
PKG125_CASES = [
    # C1 command: \phantom, \hphantom, \vphantom are off ALLOW_CMD
    ("x", r"\phantom{x}", "command"),
    ("x", r"\hphantom{x}", "command"),
    ("a b", r"a\vphantom{b}", "command"),
    # C2 shape: a backslash takes white space, or a `%` no backslash took
    ("3%", "3\\ %", "shape"),
    ("x %y", "x \\ %y", "shape"),
    ("a", "a\\ b", "shape"),
    ("1%", "1\\\\%", "shape"),
    # C3 number: percent signs ordered with the digits; L `%` only as `\%`; no ‰ ‱ ٪
    ("1%+2", r"1+2\%", "number"),
    ("n = 3", "n = 3‰", "number"),
    ("n = 3", "n = 3‱", "number"),
    ("n = 3", "n = 3٪", "number"),
    ("n = 3‰", "n = 3", "number"),
    ("n = 3", "n = 3％", "number"),
    # C4 negation: U+00AC in R against \neg, \lnot, U+00AC in T
    ("p", r"\neg p", "negation"),
    ("p", r"\lnot p", "negation"),
    ("¬p", "p", "negation"),
    # C5 shape: a backtick in L
    ("x", "x`", "shape"),
    ("x", "`x", "shape"),
]

PKG125_PASS = [
    ("3%", r"3\%"),
    ("x y", r"x\,y"),
    ("n = 3%", r"n = 3\%"),
    ("n = 3％", r"n = 3\%"),
    ("¬p", r"\neg p"),
    ("¬p", r"\lnot p"),
    ("¬p", "¬p"),
    ("x", r"\smash{x}"),
    ("x", r"x\mathstrut"),
    ("x", r"x\strut"),
]

# the delta reviewer's ten residual pairs (PKG-116 delta review, residuals 1-5)
REVIEWER_RESIDUALS = [
    ("x", r"\phantom{x}", "command"), ("a b", r"a\vphantom{b}", "command"),
    ("3%", "3\\ %", "shape"), ("x %y", "x \\ %y", "shape"),
    ("1%+2", r"1+2\%", "number"), ("n = 3", "n = 3‰", "number"),
    ("n = 3", "n = 3％", "number"),
    ("p", r"\neg p", "negation"), ("¬p", "p", "negation"),
    ("x", "x`", "shape"),
]


@pytest.mark.parametrize("r,latex,cls", PKG125_CASES + REVIEWER_RESIDUALS)
def test_pkg125_rules(r, latex, cls):
    assert guard(r, latex)[0] == cls
    assert guard(r, latex, strict=True)[0] == cls
    # strict=False is the phase-P guard, unchanged: C1-C5 only ever reject
    assert guard(r, latex, strict=False)[0] == "accepted"


@pytest.mark.parametrize("r,latex", PKG125_PASS)
def test_pkg125_pass_examples_stay_accepted(r, latex):
    for strict in (True, False):
        assert guard(r, latex, strict=strict)[0] == "accepted"


def test_pkg125_c2_scan():
    for s in ("3\\ %", "x \\ %y", "a\\ b", "1\\\\%", "%", "x%", "a\\\tb"):
        assert _raw_shape_fails(s), s
    for s in ("3\\%", "x\\,y", "x", "\\%\\%", "a\\{b\\}"):
        assert not _raw_shape_fails(s), s
    # `a\\ b` passes C2 itself; since PKG-125b C7 (a) (a backslash that takes a backslash,
    # same scan) it fails S0 before S2 (escape `\\`, `command` until PKG-125b) is reached
    assert _raw_shape_fails("a\\\\ b")
    assert guard("ab", "a\\\\ b")[0] == "shape"
    assert "command" in strict_fails("ab", "a\\\\ b", skeleton_text("ab"), skeleton_latex("a\\\\ b"))
    assert guard("ab", "a\\\\ b", strict=False)[0] == "accepted"


def test_pkg125_phantom_off_allow_cmd():
    for t in (r"\phantom", r"\hphantom", r"\vphantom"):
        assert t not in ALLOW_CMD
    for t in (r"\smash", r"\mathstrut", r"\strut", r"\neg", r"\lnot"):
        assert t in ALLOW_CMD
    assert "\\ " in ALLOW_ESC  # stays, now unreachable (out of scope)


# For these pairs, a rejection by the loose guard (strict=False) keeps its class under
# strict (the PKG-125 rules do not pre-empt it here). This is not a test of the
# reject-only property itself (that rests on the construction: every C rule adds a failing
# condition or removes an allowlist entry); pairs the loose guard accepts assert nothing here.
PKG125_LOOSE_REJECTS = [
    ("x", r"\phantom{y}"), ("3%", "3\\ %"), ("1%+2", r"1+2\%"), ("p", r"\neg q"),
    ("x", "y`"), ("n = 3", "n = 4‰"), ("¬p", "q"), ("x", r"\phantom{x"),
]


@pytest.mark.parametrize("r,latex", PKG125_LOOSE_REJECTS)
def test_pkg125_loose_reject_class_kept_under_strict(r, latex):
    loose = guard(r, latex, strict=False)[0]
    if loose != "accepted":
        assert guard(r, latex, strict=True)[0] == loose


# ------------------------------------------------------------------ PKG-125b residuals C6-C8

from paperparse.inline_skeleton import _CMD_THINSPACE_LETTER  # noqa: E402

# (R, L, class under strict=True); every pair is `accepted` under strict=False
PKG125B_CASES = [
    # C6 negation: U+FFE2 anywhere in L
    ("p", "￢p", "negation"),
    ("x", "x￢", "negation"),
    # C7 (a) shape (S0): a backslash that takes a backslash; (b) command (S2): a lone `\` token
    ("x", "x\\\\,", "shape"),
    ("x", "x\\\\,{}", "shape"),
    ("x", "x\\\\;", "shape"),
    ("x", "x\\\\!", "shape"),
    # C8 command: a command name, then `\,` / `\;` / `\!`, then a letter (the pairs reach S2)
    ("¬1", r"\ne\,g_1", "command"),
    ("¬x", r"\ne\,g{x}", "command"),
    ("2", r"2\pi\,r", "command"),
    ("2", r"2\pi\, r", "command"),
    ("2", r"2\pi\,\;r", "command"),
    # PKG-125b delta review nit 1: the `\s*` and the repetition of the C8 pattern (both pairs
    # were accepted before PKG-125b)
    ("¬1", r"\ne\, g_1", "command"),
    ("¬1", r"\ne\,\;g_1", "command"),
    # PKG-125b delta review nit 2: U+FFE2 next to a counted `\neg`, which C4 alone does not
    # catch (accepted before PKG-125b)
    ("¬p", "\\neg{}￢p", "negation"),
]

# the delta reviewer's pairs for cases 1-3 (PKG-125 delta review, new cases)
REVIEWER_CASES_125 = [
    ("p", "￢p", "negation"),                                   # case 1
    ("x", "x\\\\,", "shape"), ("x", "x\\\\,{}", "shape"),           # case 2
    ("x", "x\\\\;", "shape"), ("x", "x\\\\!", "shape"),
]


@pytest.mark.parametrize("r,latex,cls", PKG125B_CASES + REVIEWER_CASES_125)
def test_pkg125b_rules(r, latex, cls):
    assert guard(r, latex)[0] == cls
    assert guard(r, latex, strict=True)[0] == cls
    # strict=False is the phase-P guard, unchanged: C6-C8 only ever reject
    assert guard(r, latex, strict=False)[0] == "accepted"


def test_pkg125b_c7b_lone_backslash_token():
    # `x\\,`: the drop rule removes the `\,` that starts at the second backslash and leaves a
    # lone `\` token; C7 (b) puts `command` among the failing rules (after C7 (a)'s `shape`)
    sl = skeleton_latex("x\\\\,")
    assert sl.tokens == ["x", "\\"]
    assert strict_fails("x", "x\\\\,", skeleton_text("x"), sl) == ["shape", "command"]


@pytest.mark.parametrize("r", ["", "g", "¬g", "≠g", "¬", "x", "¬1"])
def test_pkg125b_ne_thinspace_g_rejected_against_any_r(r):
    assert _CMD_THINSPACE_LETTER.search(r"\ne\,g")
    assert guard(r, r"\ne\,g")[0] != "accepted"


@pytest.mark.parametrize("r,latex", [
    ("2πr", r"2\pi\,r"), ("2π r", r"2\pi\, r"), ("πr", r"\pi\,\;r"),
])
def test_pkg125b_c8_recall_side_stays_rejected(r, latex):
    # read as `\pir` (tokenizer unchanged; the recall cost is only counted in PKG-125b)
    assert _CMD_THINSPACE_LETTER.search(latex)
    assert guard(r, latex)[0] != "accepted"
    assert guard(r, latex, strict=False)[0] != "accepted"


@pytest.mark.parametrize("r,latex", [
    ("a b", r"a\,b"), ("2πr", r"2\,\pi r"), ("πr", r"\pi \,r"), ("πr", r"\pi{}\,r"),
])
def test_pkg125b_c8_untouched(r, latex):
    assert not _CMD_THINSPACE_LETTER.search(latex)
    for strict in (True, False):
        assert guard(r, latex, strict=strict)[0] == "accepted"


def test_pkg125b_c6_only_fullwidth_not():
    # U+00AC itself stays under C4 (counted against R), U+FFE2 is refused even when R has a sign
    assert guard("¬p", "¬p")[0] == "accepted"
    assert guard("¬p", "￢p")[0] == "negation"
    # PKG-125b delta review nit 2: with the sign counted by `\neg`, only C6 refuses U+FFE2
    assert guard("¬p", "\\neg{}￢p")[0] == "negation"
    assert guard("¬p", "\\neg{}￢p", strict=False)[0] == "accepted"
    assert guard("￢p", r"\neg p")[0] == "accepted"


# ------------------------------------------------------------------ PKG-125c well-formed LaTeX C9-C11

from paperparse.inline_skeleton import (  # noqa: E402
    _double_script, _script_operand_missing, untaken_special,
)

# (R, L, class under strict=True); every pair is `accepted` under strict=False
PKG125C_CASES = [
    # C9 shape (S0 raw scan): an `&`, `#` or `~` that no backslash took
    ("xy", "x&y", "shape"),
    ("xy", "x#y", "shape"),
    ("xy", "x~y", "shape"),
    ("xy", "x\\\\&y", "shape"),          # the backslash pair is taken first; `&` is free
    # C10 shape (on T): `^` / `_` with no operand, or followed by `^`, `_`, `}`
    ("x2", "x^^2", "shape"),
    ("x2", "x__2", "shape"),
    ("x2", "x^2^", "shape"),
    ("x2", "x^_2", "shape"),
    ("x", "{x^}", "shape"),              # `x^}` itself fails the brace check first
    ("x", "x_", "shape"),
    # C11 shape (on T): a double script on one base
    ("x23", "x^2^3", "shape"),
    ("xij", "x_i_j", "shape"),
    ("xabc", "x^a_b^c", "shape"),
    ("xabc", "x_a^b_c", "shape"),
    ("x23", "x^{2}^{3}", "shape"),
    ("x23", "x_2^3_{}", "shape"),
]

PKG125C_PASS = [
    ("x23", "x^2_3"),
    ("xi2", "x_i^2"),
    ("x23", "x^{2^3}"),
    ("x23", "{x^2}^3"),
    ("x2y3", "x^2y^3"),
    ("xT", r"x^\mathrm{T}"),
    # PKG-125c decision 3: a leading script (empty base) is legal TeX and stays accepted
    ("2", "^{2}"),
    ("i", "_{i}"),
    ("i2", "_{i}^{2}"),
    # escaped specials stay
    ("xy", r"x\&y"),
    ("xy", r"x\#y"),
    # an empty group is a new base
    ("x23", "x^2{}^3"),
    ("x", "x^{}"),
]

# the full-diff reviewer's six pairs (finding 3); PKG-125c review nit 3: built from
# PKG125C_CASES (all six are entries of it), so no case runs twice
REVIEWER_LATEX_125C = ("x^^2", "x__2", "x^2^", "x&y", "x#y", "x~y")
REVIEWER_CASES_125C = [c for c in PKG125C_CASES if c[1] in REVIEWER_LATEX_125C]


def test_pkg125c_reviewer_cases_are_in_the_case_list():
    assert sorted(c[1] for c in REVIEWER_CASES_125C) == sorted(REVIEWER_LATEX_125C)
    assert all(c[2] == "shape" for c in REVIEWER_CASES_125C)


@pytest.mark.parametrize("r,latex,cls", PKG125C_CASES)
def test_pkg125c_rules(r, latex, cls):
    assert guard(r, latex)[0] == cls
    assert guard(r, latex, strict=True)[0] == cls
    # strict=False is the phase-P guard, unchanged: C9-C11 only ever reject
    assert guard(r, latex, strict=False)[0] == "accepted"


@pytest.mark.parametrize("r,latex", PKG125C_PASS)
def test_pkg125c_pass_examples_stay_accepted(r, latex):
    for strict in (True, False):
        assert guard(r, latex, strict=strict)[0] == "accepted"


def test_pkg125c_c9_scan():
    for s in ("x&y", "x#y", "x~y", "&", "x\\\\&y", "\\\\~"):
        assert untaken_special(s) and _raw_shape_fails(s), s
    for s in (r"x\&y", r"x\#y", r"\~", "x", r"a\%b"):
        assert not untaken_special(s), s
    # the C9 condition is part of the C2 scan: whenever it holds, the scan fails
    import random
    rnd = random.Random(125)
    for _ in range(3000):
        s = "".join(rnd.choice("ab&#~\\ %{}") for _ in range(rnd.randint(0, 8)))
        if untaken_special(s):
            assert _raw_shape_fails(s), s


def test_pkg125c_c10_tokens():
    tok = lambda s: skeleton_latex(s).tokens  # noqa: E731
    for s in ("x^^2", "x__2", "x^2^", "x^_2", "x^}", "x_", "^", "x^\\,", "x_}"):
        assert _script_operand_missing(tok(s)), s
    for s in ("x^2", "x_{i}", "x^{}", "^{2}", r"x^\alpha", r"x\^2", r"x\_2"):
        assert not _script_operand_missing(tok(s)), s


def test_pkg125c_c11_atoms():
    tok = lambda s: skeleton_latex(s).tokens  # noqa: E731
    for s in ("x^2^3", "x_i_j", "x^a_b^c", "x_a^b_c", "x^{a}^{b}", "{x}^2^3", "^2^3",
              "x^2_3^4_5"):
        assert _double_script(tok(s)), s
    for s in ("x^2_3", "x_i^2", "x^{2^3}", "{x^2}^3", "x^2y^3", r"x^\mathrm{T}", "^{2}",
              "_{i}^{2}", "x^2{}^3", "x", r"\sum_{i=1}^{n} a_i^2"):
        assert not _double_script(tok(s)), s


def test_pkg125c_strict_fails_reports_shape_once():
    # C9, C10 and C11 together still give one `shape` entry (rule order unchanged); PKG-125c
    # review nit 1: `x^2^3~y_` triggers all three (`x^^2^3~` does not trigger C11)
    r, latex = "x23y", "x^2^3~y_"
    T = skeleton_latex(latex).tokens
    assert untaken_special(latex)            # C9
    assert _script_operand_missing(T)        # C10
    assert _double_script(T, nested=False, cmd_operand=False, prime=False)  # C11 alone
    fails = strict_fails(r, latex, skeleton_text(r), skeleton_latex(latex))
    assert fails.count("shape") == 1 and fails[0] == "shape"



# ------------------------------------------------------------------ PKG-125d C12-C14, shape_fails

from paperparse.inline_skeleton import shape_fails  # noqa: E402

# (R, L, rule); each is `shape` under strict and `accepted` under strict=False
PKG125D_CASES = [
    # C12: C11 inside every balanced group, at every depth
    ("x23", "{x^2^3}", "C12"),
    ("ex23", "e^{x^2^3}", "C12"),
    ("x23", r"\mathrm{x^2^3}", "C12"),
    ("x23y", r"\frac{x^2^3}{y}", "C12"),
    ("x23", "{{x_2_3}}", "C12"),
    # C13: a command operand takes the balanced groups that follow it directly
    ("xT2", r"x^\mathrm{T}^2", "C13"),
    ("xa2", r"x^\hat{a}^2", "C13"),
    ("x234", r"x^\frac{2}{3}^4", "C13"),
    ("xα2", r"x^\alpha ^2", "C13"),
    # PKG-125d decision 3: legal TeX, rejected (accepted over-rejection)
    ("xαy2", r"x^\alpha {y}^2", "C13"),
    # C14: a prime after `^` on one base
    ("x2'", "x^2'", "C14"),
    ("x2'", "x^{2}'", "C14"),
    ("x23'", "x^2_3'", "C14"),
    ("x'2'", "x'^2'", "C14"),
    ("x'", r"x^\prime'", "C14"),
]

PKG125D_PASS = [
    ("xT", r"x^\mathrm{T}"),
    ("x23", r"x^\frac{2}{3}"),
    ("xTi", r"x^\mathrm{T}_i"),
    ("xαy2", r"x^\alpha y^2"),
    ("x'2", "x'^2"),
    ("x''", "x''"),
    ("x'i", "x'_i"),
    ("xi'", "x_i'"),
    ("xi'2", "x_i'^2"),
    ("x2'", "x^{2'}"),
    ("f'(x)2", "f'(x)^2"),
    # unchanged outcomes, tested again
    ("x23", "{x^2}^3"),
    ("x23", "x^{2^3}"),
    ("x2y3", "x^2y^3"),
    ("2", "^{2}"),
    ("i", "_{i}"),
    ("i2", "_{i}^{2}"),
]


@pytest.mark.parametrize("r,latex,rule", PKG125D_CASES)
def test_pkg125d_rules(r, latex, rule):
    assert guard(r, latex)[0] == "shape"
    assert guard(r, latex, strict=True)[0] == "shape"
    assert shape_fails(latex)
    # strict=False is the phase-P guard, unchanged: C12-C14 only ever reject
    assert guard(r, latex, strict=False)[0] == "accepted"


@pytest.mark.parametrize("r,latex", PKG125D_PASS)
def test_pkg125d_pass_examples_stay_accepted(r, latex):
    assert not shape_fails(latex)
    for strict in (True, False):
        assert guard(r, latex, strict=strict)[0] == "accepted"


@pytest.mark.parametrize("r,latex,rule", PKG125D_CASES)
def test_pkg125d_each_case_is_its_rule(r, latex, rule):
    """The case fails with every rule on and passes with exactly its own rule switched off."""
    T = skeleton_latex(latex).tokens
    assert _double_script(T)
    off = {"C12": "nested", "C13": "cmd_operand", "C14": "prime"}[rule]
    assert not _double_script(T, **{off: False})
    assert not _double_script(T, nested=False, cmd_operand=False, prime=False)


@pytest.mark.parametrize("r,latex,cls", PKG125C_CASES)
def test_pkg125d_shape_fails_on_the_125c_cases(r, latex, cls):
    # every PKG-125c case is still `shape`, and the shared predicate says so on L alone
    assert shape_fails(latex)


@pytest.mark.parametrize("r,latex", PKG125C_PASS)
def test_pkg125d_shape_fails_on_the_125c_pass_examples(r, latex):
    assert not shape_fails(latex)


def test_pkg125d_shape_fails_basic_conditions():
    for s in ("", " x", "x ", "x\\", "x\\\\", "3\\ %", "3\\\\,%", "x`", "x&y", "x^^2",
              "x^2^3"):
        assert shape_fails(s), s
    for s in ("x", r"x\,y", r"3\%", r"\alpha", "x^{2^3}", "x'^2"):
        assert not shape_fails(s), s


def test_pkg125d_shape_fails_equals_strict_s0():
    """`shape_fails(L)` is the S0 result of `strict_fails` (random property test)."""
    import random
    rnd = random.Random(1250)
    alphabet = ["x", "y", "2", "^", "_", "{", "}", "'", " ", "\\", "%", "&", "~", "`",
                r"\alpha", r"\mathrm", r"\frac", r"\prime", r"\,", r"\%", r"\ "]
    n_true = 0
    for _ in range(4000):
        latex = "".join(rnd.choice(alphabet) for _ in range(rnd.randint(0, 9)))
        r = "x"
        fails = strict_fails(r, latex, skeleton_text(r), skeleton_latex(latex))
        assert ("shape" in fails) == shape_fails(latex), latex
        n_true += shape_fails(latex)
    assert 0 < n_true < 4000
