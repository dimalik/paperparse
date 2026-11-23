"""Letter / digit / operator skeleton of a text-layer range and of a LaTeX string (PKG-116).

Port of the inline-math guard tables of PKG-115 D4 / PKG-118 D4' (glyph and spelling
variants of existing ops entries), plus the three corrections of PKG-116 amendment 10a-1
behind `VARIANTS_10A`:

- V1 `ne`, text side: a U+0338 followed by zero or more white-space characters and then
  `=`, or a U+0338 directly after `=`, gives one `ne` and no `eq` for that `=`; each `=` is
  used once, left to right.
- V2 angle brackets (`angle_ok`, used by `inline_overlay.brackets_ok`).
- V3 the text glyph U+2206 INCREMENT maps to the Greek name `Delta`.

skeleton_text(r)  -> Skel for a text-layer string
skeleton_latex(l) -> Skel for a LaTeX string (inline math body, no delimiters)

Skel.alnum : Counter of ASCII letters (case kept) and digits after NFKD, Greek letters as
             canonical names (glyph variants folded to one name).
Skel.ops   : Counter of relation / operator sign names from one two-way table.
Skel.sign_unchecked : signs of the text side outside both tables (ignored, counted).
Skel.cmd_dropped    : LaTeX commands outside every table (dropped, argument kept, counted).

The tables are fixed; no file path, model name or document-specific content belongs here.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

__all__ = ["VARIANTS_10A", "Skel", "skeleton_text", "skeleton_latex", "braces_balanced",
           "angle_ok", "latex_tokens", "latex_stream", "strict_class", "strict_fails", "refused_tokens",
           "untaken_special", "shape_fails",
           "NEG_CMD", "TWO_D_CMD", "ALLOW_CMD", "ALLOW_ESC", "STRICT_CLASSES"]

# PKG-116 amendment 10a-1: V1-V3 as one set (decided by the counted port check, all or
# nothing). Read as the default argument `variants` of the guard functions.
VARIANTS_10A = True  # PKG-116 port check, step 2: bars VB1-VB5 hold

# ------------------------------------------------------------------ LaTeX tokens
# Same definition as `paperparse.bench.score.latex_tokens` (copied so that the pipeline does
# not import the benchmark scorer; equality is a unit test).
_LATEX_DROP = re.compile(r"\\left(?![A-Za-z])|\\right(?![A-Za-z])|\\[,!;]|\s+")
_LATEX_UNIFY = re.compile(r"\\(?:text|operatorname)(?![A-Za-z])")
_LATEX_TOKEN = re.compile(r"\\[A-Za-z]+|\\.|.", re.S)


def latex_tokens(s: str) -> list[str]:
    s = _LATEX_UNIFY.sub(r"\\mathrm", s)
    s = _LATEX_DROP.sub("", s)
    return _LATEX_TOKEN.findall(s)


# ------------------------------------------------------------------ Greek letters
# canonical name -> glyphs (lower case variants folded: epsilon, phi, theta, rho, pi, sigma,
# kappa each have two glyphs mapping to one name)
_GREEK_GLYPHS: dict[str, str] = {
    "alpha": "α", "beta": "βϐ", "gamma": "γ", "delta": "δ", "epsilon": "εϵ", "zeta": "ζ",
    "eta": "η", "theta": "θϑ", "iota": "ι", "kappa": "κϰ", "lambda": "λ", "mu": "μµ",
    "nu": "ν", "xi": "ξ", "omicron": "ο", "pi": "πϖ", "rho": "ρϱ", "sigma": "σς",
    "tau": "τ", "upsilon": "υ", "phi": "φϕ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θϴ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π",
    "Sigma": "Σ", "Upsilon": "Υϒ", "Phi": "Φ", "Psi": "Ψ", "Omega": "ΩΩ",
}
# Greek capitals written with Latin letters in LaTeX
_GREEK_AS_LATIN = {"Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K",
                   "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X"}
GREEK_CHAR: dict[str, str] = {g: name for name, gs in _GREEK_GLYPHS.items() for g in gs}
# V3 (amendment 10a-1): the text glyph U+2206 INCREMENT is the name `Delta`
_GREEK_CHAR_10A: dict[str, str] = {**GREEK_CHAR, "\u2206": "Delta"}

GREEK_CMD: dict[str, str] = {"\\" + name: name for name in _GREEK_GLYPHS}
GREEK_CMD.update({"\\varepsilon": "epsilon", "\\varphi": "phi", "\\vartheta": "theta",
                  "\\varrho": "rho", "\\varpi": "pi", "\\varsigma": "sigma",
                  "\\varkappa": "kappa", "\\varbeta": "beta",
                  "\\varGamma": "Gamma", "\\varDelta": "Delta", "\\varTheta": "Theta",
                  "\\varLambda": "Lambda", "\\varXi": "Xi", "\\varPi": "Pi",
                  "\\varSigma": "Sigma", "\\varUpsilon": "Upsilon", "\\varPhi": "Phi",
                  "\\varPsi": "Psi", "\\varOmega": "Omega"})
del GREEK_CMD["\\omicron"]  # not a LaTeX command; "o" is written

# letter-like commands whose glyph NFKD-folds to an ASCII letter on the text side
# ("ℓ" folds to "l", so \ell must give "l")
LETTER_CMD: dict[str, str] = {"\\ell": "l", "\\imath": "i", "\\jmath": "j"}

FUNC_CMD = frozenset({"\\log", "\\ln", "\\exp", "\\sin", "\\cos", "\\tan", "\\max", "\\min",
                      "\\arg", "\\sup", "\\inf", "\\lim", "\\det", "\\Pr", "\\gcd", "\\dim",
                      "\\ker", "\\deg"})

# ------------------------------------------------------------------ operator signs
# name -> (LaTeX spellings, text glyphs)
_OPS: dict[str, tuple[tuple[str, ...], str]] = {
    "eq": (("=",), "="),
    "plus": (("+",), "+"),
    "lt": (("<", "\\lt"), "<"),
    "gt": ((">", "\\gt"), ">"),
    "minus": (("-",), "-−"),
    "le": (("\\le", "\\leq", "\\leqslant", "\\leqq"), "≤⩽≦"),
    "ge": (("\\ge", "\\geq", "\\geqslant", "\\geqq"), "≥⩾≧"),
    "ne": (("\\ne", "\\neq"), "≠"),
    "in": (("\\in",), "∈"),
    "times": (("\\times",), "×"),
    "cdot": (("\\cdot",), "·⋅"),
    "pm": (("\\pm",), "±"),
    "approx": (("\\approx",), "≈"),
    "sim": (("\\sim",), "∼~"),
    "to": (("\\to", "\\rightarrow"), "→"),
    "infty": (("\\infty",), "∞"),
    "partial": (("\\partial",), "∂"),
    "nabla": (("\\nabla",), "∇"),
    "sum": (("\\sum",), "∑"),
    "prod": (("\\prod",), "∏"),
    "int": (("\\int",), "∫"),
    "subset": (("\\subset",), "⊂"),
    "subseteq": (("\\subseteq",), "⊆"),
    "cup": (("\\cup",), "∪"),
    "cap": (("\\cap",), "∩"),
    "forall": (("\\forall",), "∀"),
    "exists": (("\\exists",), "∃"),
    "propto": (("\\propto",), "∝"),
    "equiv": (("\\equiv",), "≡"),
}
OPS_TEX: dict[str, str] = {s: n for n, (ts, _) in _OPS.items() for s in ts}
OPS_CHAR: dict[str, str] = {c: n for n, (_, cs) in _OPS.items() for c in cs}
# On the LaTeX side "~" is a non-breaking space, not \sim
_OPS_CHAR_LATEX = {c: n for c, n in OPS_CHAR.items() if c != "~"}


@dataclass
class Skel:
    alnum: Counter = field(default_factory=Counter)
    ops: Counter = field(default_factory=Counter)
    sign_unchecked: int = 0
    cmd_dropped: int = 0
    # PKG-116 10b-2 (read by the strict rules only): every alnum / ops entry in the order it
    # was emitted; the NFKD components no table counted; the token stream T (LaTeX side)
    seq: list[str] = field(default_factory=list)
    uncounted: list[str] = field(default_factory=list)
    tokens: list[str] = field(default_factory=list)

    def add_alnum(self, name: str) -> None:
        self.alnum[name] += 1
        self.seq.append(name)

    def add_op(self, name: str) -> None:
        self.ops[name] += 1
        self.seq.append(name)


def _char(c: str, sk: Skel, ops_table: dict[str, str], count_signs: bool,
          greek: dict[str, str]) -> None:
    """One character -> skeleton entries (tables first, then NFKD)."""
    if c in ops_table:
        sk.add_op(ops_table[c])
        return
    if c in greek:
        sk.add_alnum(greek[c])
        return
    if c in _GREEK_AS_LATIN:
        sk.add_alnum(_GREEK_AS_LATIN[c])
        return
    for d in unicodedata.normalize("NFKD", c):
        if d.isascii() and d.isalnum():
            sk.add_alnum(d)
        elif d in greek:
            sk.add_alnum(greek[d])
        elif d in _GREEK_AS_LATIN:
            sk.add_alnum(_GREEK_AS_LATIN[d])
        elif d in ops_table:
            sk.add_op(ops_table[d])
        elif d.isspace() or unicodedata.category(d).startswith("M"):
            continue
        else:
            sk.uncounted.append(d)
            if count_signs:
                sk.sign_unchecked += 1


_STROKE = "\u0338"  # COMBINING LONG SOLIDUS OVERLAY (U+2260 = "=" + U+0338 under NFD)


def skeleton_text(r: str, variants: bool = VARIANTS_10A) -> Skel:
    sk = Skel()
    greek = _GREEK_CHAR_10A if variants else GREEK_CHAR
    used: set[int] = set()  # V1: indices of "=" already read as part of a `ne`
    i = 0
    while i < len(r):
        c = r[i]
        nxt = r[i + 1] if i + 1 < len(r) else ""
        if variants:
            if i in used:
                i += 1
                continue
            # V1: "=" directly followed by a stroke
            if c == "=" and nxt == _STROKE:
                sk.add_op("ne")
                i += 2
                continue
            # V1: a stroke, zero or more white-space characters, then "="
            if c == _STROKE:
                j = i + 1
                while j < len(r) and r[j].isspace():
                    j += 1
                if j < len(r) and r[j] == "=":
                    sk.add_op("ne")
                    used.add(j)
                    i += 1
                    continue
        # PKG-118 D4': a stroke directly before or after "=" gives one `ne` and no `eq`
        elif (c == "=" and nxt == _STROKE) or (c == _STROKE and nxt == "="):
            sk.add_op("ne")
            i += 2
            continue
        _char(c, sk, OPS_CHAR, True, greek)
        i += 1
    return sk


_CMD_SPACE = re.compile(r"(\\[A-Za-z]+)\s+")
# PKG-118 D4': "\not=" and "\not =" are spellings of \ne
_NOT_EQ = re.compile(r"\\not\s*=")


def latex_stream(l: str) -> list[str]:
    """T: the token stream `skeleton_latex` reads (after `_NOT_EQ` and `_CMD_SPACE`)."""
    # latex_tokens drops white space before it tokenizes, so "\\le b" would become one
    # command "\\leb"; a space that ends a command name is made an empty group first
    l = _NOT_EQ.sub(r"\\ne{}", l)
    return latex_tokens(_CMD_SPACE.sub(r"\1{}", l))


def skeleton_latex(l: str, variants: bool = VARIANTS_10A) -> Skel:
    sk = Skel()
    greek = _GREEK_CHAR_10A if variants else GREEK_CHAR
    sk.tokens = latex_stream(l)
    for t in sk.tokens:
        if t.startswith("\\") and len(t) > 1 and t[1:].isalpha():
            if t in GREEK_CMD:
                sk.add_alnum(GREEK_CMD[t])
            elif t in LETTER_CMD:
                sk.add_alnum(LETTER_CMD[t])
            elif t in FUNC_CMD:
                for ch in t[1:]:
                    sk.add_alnum(ch)
            elif t in OPS_TEX:
                sk.add_op(OPS_TEX[t])
            else:
                sk.cmd_dropped += 1  # command dropped; its argument tokens follow and are kept
            continue
        if t.startswith("\\"):  # escaped character, e.g. \{ \% \_ : punctuation, ignored
            continue
        if t in OPS_TEX:
            sk.add_op(OPS_TEX[t])
            continue
        _char(t, sk, _OPS_CHAR_LATEX, False, greek)
    return sk


def braces_balanced(l: str) -> bool:
    depth = 0
    i = 0
    while i < len(l):
        c = l[i]
        if c == "\\":
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    return depth == 0


# ------------------------------------------------------------------ V2 angle brackets
ANGLE_OPEN = frozenset("\u27e8\u2329\u3008")
ANGLE_CLOSE = frozenset("\u27e9\u232a\u3009")
ANGLE_BAR = frozenset("\u007c\u2223")


def angle_ok(r: str) -> bool:
    """V2: for every prefix of `r`, closers <= openers + bars; for every suffix, openers <=
    closers + bars (angle openers / closers and bars as in amendment 10a-1)."""
    o = c = b = 0
    for ch in r:
        o += ch in ANGLE_OPEN
        c += ch in ANGLE_CLOSE
        b += ch in ANGLE_BAR
        if c > o + b:
            return False
    o = c = b = 0
    for ch in reversed(r):
        o += ch in ANGLE_OPEN
        c += ch in ANGLE_CLOSE
        b += ch in ANGLE_BAR
        if o > c + b:
            return False
    return True


# ------------------------------------------------------------------ PKG-116 10b-2: strict rules
# Closed lists of amendment 10b-2 (frozen after strict.lock; nothing is added by the worker).


def _cmds(s: str) -> frozenset[str]:
    return frozenset(s.split())


NEG_CMD = _cmds(r"""
\ne \neq \not \notin \notni \nless \ngtr \nleq \ngeq \nleqslant \ngeqslant \nsubset
\nsupset \nsubseteq \nsupseteq \nsim \ncong \nequiv \napprox \nexists \nmid \nparallel \nprec
\nsucc \npreceq \nsucceq \nvdash \nvDash \nrightarrow \nleftarrow \nRightarrow \nLeftarrow
\nleftrightarrow \nLeftrightarrow
""")
TWO_D_CMD = _cmds(r"""
\frac \dfrac \tfrac \cfrac \binom \dbinom \tbinom \over \choose \atop \stackrel
\overset \underset \substack \xrightarrow \xleftarrow \overbrace \underbrace
""")
ALLOW_ESC = _cmds(r"\{ \} \| \: \> \_ \& \# \%") | {"\\ "}
ALLOW_CMD = TWO_D_CMD | _cmds(r"""
\mathrm \mathbf \mathit \mathsf \mathtt \mathcal \mathbb \mathfrak \mathscr
\mathbbm \mathds \mathnormal \boldsymbol \bm \pmb \textbf \textit \textrm \textsf \texttt
\textsc \textnormal \textup \emph \rm \bf \it \cal \sf \tt \mbox \hbox \displaystyle
\textstyle \scriptstyle \scriptscriptstyle
\hat \widehat \tilde \widetilde \bar \overline \underline \vec \dot \ddot \dddot
\check \breve \acute \grave \mathring \overrightarrow \overleftarrow \overleftrightarrow
\sqrt \limits \nolimits \smash \mathstrut \strut \big \Big \bigg \Bigg \bigl \bigr \Bigl \Bigr \biggl
\biggr \Biggl \Biggr \bigm \Bigm \middle \mathop \mathrel \mathbin \mathord \mathopen
\mathclose \mathpunct \mathinner \prime \quad \qquad \enspace \thinspace \medspace
\thickspace \negthinspace \space \nobreak \allowbreak
\dots \ldots \cdots \vdots \ddots \dotsc \dotsb \dotsm \dotsi \dotso \cdotp \colon
\langle \rangle \lvert \rvert \lVert \rVert \vert \Vert \lfloor \rfloor \lceil
\rceil \lbrace \rbrace \lbrack \rbrack \backslash \mid \parallel
\leftarrow \gets \Rightarrow \Leftarrow \Leftrightarrow \leftrightarrow \mapsto
\longmapsto \longrightarrow \longleftarrow \Longrightarrow \Longleftarrow
\Longleftrightarrow \longleftrightarrow \implies \impliedby \iff \uparrow \downarrow
\Uparrow \Downarrow \updownarrow \nearrow \searrow \swarrow \nwarrow \hookrightarrow
\hookleftarrow \rightharpoonup \leftharpoonup \rightleftharpoons \leadsto \rightsquigarrow
\twoheadrightarrow \rightarrowtail
\ll \gg \lll \ggg \simeq \cong \asymp \doteq \triangleq \coloneqq \eqqcolon
\prec \succ \preceq \succeq \lesssim \gtrsim \lessapprox \gtrapprox \approxeq \backsim
\sqsubset \sqsubseteq \sqsupset \sqsupseteq \supset \supseteq \subsetneq \supsetneq \lneq
\gneq \lneqq \gneqq \ni \owns \perp \models \vdash \dashv \vDash \Vdash \bowtie \smile
\frown \therefore \because
\mp \div \ast \star \circ \bullet \oplus \ominus \otimes \oslash
\odot \wedge \land \vee \lor \setminus \smallsetminus \sqcup \sqcap \uplus \amalg \dagger
\ddagger \dag \ddag \wr \diamond \bigtriangleup \bigtriangledown \triangleleft
\triangleright \lhd \rhd \neg \lnot \top \bot \intercal \angle \measuredangle \triangle
\square \Box \blacksquare \lozenge \Diamond \emptyset \varnothing \complement \surd \sharp
\flat \natural \checkmark \degree \bigcup \bigcap \bigoplus \bigotimes \bigodot \bigvee
\bigwedge \bigsqcup \biguplus \coprod \oint \iint \iiint \idotsint
""")
# PKG-125 C1 (class `command`): `\phantom`, `\hphantom`, `\vphantom` are off `ALLOW_CMD`
# (they hide their argument, so a counted letter is not printed). Reject-only: an entry is
# removed from an allowlist, so S2 refuses more and accepts nothing new.
KNOWN_CMD = frozenset(GREEK_CMD) | frozenset(LETTER_CMD) | FUNC_CMD | frozenset(
    t for t in OPS_TEX if t.startswith("\\")) | NEG_CMD | ALLOW_CMD

_R_CONTENT = frozenset({"Lu", "Ll", "Lt", "Lo", "Nd", "Nl", "No"})  # S1, R side (Lm exempt)
STRICT_CLASSES = ("shape", "charset", "command", "number", "negation", "order")


def is_command(t: str) -> bool:
    return t.startswith("\\") and len(t) > 1 and t[1:].isalpha()


def is_escape(t: str) -> bool:
    return t.startswith("\\") and len(t) == 2 and not t[1].isalpha()


def _plain(c: str) -> list[str]:
    """NFKD characters of `c` without white space and without category M*."""
    return [d for d in unicodedata.normalize("NFKD", c)
            if not d.isspace() and not unicodedata.category(d).startswith("M")]


def _digits(items: list[str]) -> list[tuple[str, str]]:
    out = []
    for i, x in enumerate(items):
        if len(x) == 1 and x in "0123456789":
            prev = items[i - 1] if i else ""
            out.append((x, prev if prev in (".", ",") else ""))
    return out


# PKG-125 C3 (c): percent-like signs that are not `%` under NFKD (per mille, per ten
# thousand, Arabic percent)
_PERCENT_LIKE = frozenset("‰‱٪")
# PKG-125 C4: the LaTeX tokens that print a logical negation sign
_NOT_SIGN = "¬"
_NOT_TOKENS = frozenset({"\\neg", "\\lnot", _NOT_SIGN})
# PKG-125b C6: U+FFE2 FULLWIDTH NOT SIGN (NFKD -> U+00AC on the R side, a plain token on the
# L side) is refused anywhere in L
_FULLWIDTH_NOT = "\uffe2"
# PKG-125b C8: a command name directly followed by one or more of `\,` `\;` `\!` and then a
# letter; the tokenizer's drop rule would join the command to the letter (`\ne\,g` -> `\neg`)
_CMD_THINSPACE_LETTER = re.compile(r"\\[A-Za-z]+(?:\\[,;!]\s*)+[A-Za-z]")
# PKG-125c C9: `&` (alignment tab), `#` (macro parameter) and `~` (active non-breaking
# space) are refused when no backslash took them (`\&`, `\#` stay)
_RAW_SPECIAL = frozenset("&#~")
_SCRIPT_OPS = frozenset({"^", "_"})


def untaken_special(latex: str) -> bool:
    """PKG-125c C9 on the raw string, the scan of `_raw_shape_fails` (a backslash takes the
    next character with it): True when an `&`, `#` or `~` occurs that no backslash took.
    Also read by `render_md.latex_renderable`."""
    i = 0
    while i < len(latex):
        if latex[i] == "\\":
            i += 2
            continue
        if latex[i] in _RAW_SPECIAL:
            return True
        i += 1
    return False


def _script_operand_missing(T: list[str]) -> bool:
    """PKG-125c C10 on T: a token `^` or `_` whose next token is missing, or is `^`, `_` or
    `}` (`x^^2`, `x__2`, `x^2^`, `x^_2`, `x^}` fail)."""
    for i, t in enumerate(T):
        if t in _SCRIPT_OPS and (i + 1 == len(T) or T[i + 1] in ("^", "_", "}")):
            return True
    return False


def _atoms(T: list[str]) -> list[list[str]]:
    """PKG-125c C11: T as atoms; a balanced `{...}` group is one atom, any other token is one
    atom (an unmatched `{` or `}` is a one-token atom)."""
    out: list[list[str]] = []
    i = 0
    while i < len(T):
        if T[i] == "{":
            depth, j = 0, i
            while j < len(T):
                depth += (T[j] == "{") - (T[j] == "}")
                if depth == 0:
                    break
                j += 1
            if j < len(T):
                out.append(T[i:j + 1])
                i = j + 1
                continue
        out.append([T[i]])
        i += 1
    return out


def _is_group(a: list[str]) -> bool:
    """A balanced `{...}` group atom of `_atoms` (an unmatched brace is a one-token atom)."""
    return len(a) >= 2 and a[0] == "{"


def _double_script_flat(atoms: list[list[str]], cmd_operand: bool, prime: bool) -> bool:
    """C11 (with C13 / C14) on one atom list, without looking into groups."""
    seen: set[str] = set()
    i = 0
    while i < len(atoms):
        a = atoms[i]
        if len(a) == 1 and a[0] in _SCRIPT_OPS:
            if a[0] in seen:
                return True
            seen.add(a[0])
            i += 2  # the operator and its operand atom
            # PKG-125d C13, an added failing condition (reject-only): a command operand takes
            # every balanced group atom that follows it directly, so those groups no longer
            # start a new base (`x^\mathrm{T}^2`, `x^\frac{2}{3}^4`, `x^\alpha ^2` fail)
            if cmd_operand and i - 1 < len(atoms) and len(atoms[i - 1]) == 1 \
                    and is_command(atoms[i - 1][0]):
                while i < len(atoms) and _is_group(atoms[i]):
                    i += 1
            continue
        # PKG-125d C14, an added failing condition (reject-only): a prime (U+0027) is a
        # superscript; it does not start a new base and takes no operand; it fails when `^`
        # was already seen on this base (`x^2'`, `x'^2'` fail; `x'^2`, `x''`, `x_i'` pass)
        if prime and a == ["'"]:
            if "^" in seen:
                return True
            i += 1
            continue
        seen = set()  # a new base
        i += 1
    return False


def _double_script(T: list[str], *, nested: bool = True, cmd_operand: bool = True,
                   prime: bool = True) -> bool:
    """PKG-125c C11 on T: a double script on one base. After a script operator and its operand
    atom, the same operator again, directly or after one other script, fails; any atom that is
    neither a script operator nor a script operand starts a new base (`x^2^3`, `x_i_j`,
    `x^a_b^c` fail; `x^2_3`, `x_i^2`, `x^{2^3}`, `{x^2}^3`, `x^2y^3`, `x^\\mathrm{T}`, `^{2}`
    pass). With two operators, "again after one other script" is "seen before on this base".

    PKG-125d (each an added failing condition, reject-only; the keyword switches exist only so
    that a rule's effect can be counted, every caller uses the defaults):
    C12 `nested` — the same check on the tokens inside every balanced group, at every depth
    (`{x^2^3}`, `e^{x^2^3}`, `\\frac{x^2^3}{y}` fail);
    C13 `cmd_operand` — a command operand takes the balanced groups that follow it directly;
    C14 `prime` — `'` keeps the base and fails after a `^` on it."""
    stack = [_atoms(T)]
    while stack:
        atoms = stack.pop()
        if _double_script_flat(atoms, cmd_operand, prime):
            return True
        # PKG-125d C12, an added failing condition (reject-only): every group's content too
        if nested:
            stack.extend(_atoms(a[1:-1]) for a in atoms if _is_group(a))
    return False


def _raw_shape_fails(latex: str) -> bool:
    """PKG-125 C2 on the raw string: scanned left to right, a backslash takes the next
    character with it; True when a backslash takes a white-space character, or a `%` occurs
    that no backslash took. PKG-125b C7 (a): also True when a backslash takes a backslash.
    (`3\\ %`, `a\\ b`, `1\\\\%`, `a\\\\ b`, `x\\\\,` fail; `3\\%`, `x\\,y` pass.) PKG-125c C9:
    also True when an `&`, `#` or `~` occurs that no backslash took (`x&y`, `x\\\\&y` fail;
    `x\\&y`, `x\\#y` pass)."""
    i = 0
    while i < len(latex):
        c = latex[i]
        if c == "\\":
            if i + 1 < len(latex) and latex[i + 1].isspace():
                return True
            # PKG-125b C7 (a), an added failing condition (reject-only)
            if i + 1 < len(latex) and latex[i + 1] == "\\":
                return True
            i += 2
            continue
        if c == "%":
            return True
        # PKG-125c C9, an added failing condition (reject-only)
        if c in _RAW_SPECIAL:
            return True
        i += 1
    return False


def shape_fails(latex: str) -> bool:
    """S0 `shape` of the strict rules, computed from the LaTeX string alone (T =
    `latex_stream(latex)`): empty, white space at either end, an odd number of trailing
    backslashes, the raw scan (PKG-125 C2, PKG-125b C7 (a), PKG-125c C9), a backtick (PKG-125
    C5), a script operator without an operand (PKG-125c C10) or a double script (PKG-125c C11,
    PKG-125d C12-C14). PKG-125d: the one predicate of `strict_fails` and
    `render_md.latex_renderable`, so that guard and renderer cannot drift."""
    if not latex or latex[0].isspace() or latex[-1].isspace() \
            or (len(latex) - len(latex.rstrip("\\"))) % 2 == 1 \
            or _raw_shape_fails(latex) or "`" in latex:
        return True
    T = latex_stream(latex)
    return _script_operand_missing(T) or _double_script(T)


def _number_seq(items: list[str], pct: str) -> list[tuple[str, str]]:
    """PKG-125 C3 (a): the S3 digit list (digit, `.` / `,` predecessor) with the percent
    signs (items equal to `pct`) inserted in order as ("%", "")."""
    out = []
    for i, x in enumerate(items):
        if len(x) == 1 and x in "0123456789":
            prev = items[i - 1] if i else ""
            out.append((x, prev if prev in (".", ",") else ""))
        elif x == pct:
            out.append(("%", ""))
    return out


def refused_tokens(tokens: list[str]) -> list[str]:
    """S2: command tokens outside every table and ALLOW_CMD; escape tokens outside ALLOW_ESC."""
    return [t for t in tokens
            if (is_command(t) and t not in KNOWN_CMD) or (is_escape(t) and t not in ALLOW_ESC)]


def strict_fails(r: str, latex: str, sr: Skel, sl: Skel) -> list[str]:
    """S0-S5 of amendment 10b-2 on a pair whose skeletons already agree (alnum and ops):
    the classes of every rule that fails, in rule order. `sr` / `sl` are the skeletons of
    `r` / `latex` computed with the same `variants`."""
    T = sl.tokens
    out: list[str] = []
    # S0 shape: empty, white space at either end, odd number of trailing backslashes
    # PKG-125 C2 (backslash + white space, or a `%` no backslash took) and C5 (a backtick,
    # which can open a Markdown code span): added failing conditions, reject-only
    # PKG-125b C7 (a) (a backslash that takes a backslash) is in the same raw scan
    # PKG-125c C9 (an `&`, `#` or `~` no backslash took; same raw scan), C10 (a script
    # operator without an operand) and C11 (a double script on one base), both on T: added
    # failing conditions, reject-only
    # PKG-125d C12-C14 (inside `_double_script`): added failing conditions, reject-only.
    # PKG-125d: the whole S0 condition is `shape_fails(latex)` (T = latex_stream(latex), the
    # same stream as `sl.tokens`), shared with the renderer
    if shape_fails(latex):
        out.append("shape")
    # S1 charset
    if any(unicodedata.category(d)[0] in "LN" for d in sl.uncounted) \
            or any(unicodedata.category(d)[0] in "LN"
                   for t in T if is_escape(t) for d in _plain(t[1])) \
            or any(unicodedata.category(d) in _R_CONTENT for d in sr.uncounted):
        out.append("charset")
    # S2 command
    # PKG-125b C7 (b) (a token of T that is a lone backslash) and C8 (raw L: a command name,
    # then `\,` / `\;` / `\!`, then a letter): added failing conditions, reject-only
    if refused_tokens(T) or "\\" in T or _CMD_THINSPACE_LETTER.search(latex):
        out.append("command")
    # S3 number
    f_r = [d for c in r for d in _plain(c)]
    f_l: list[str] = []
    for t in T:
        if t in ("{", "}"):
            continue
        if len(t) == 1:
            f_l += _plain(t)
        else:
            f_l.append(t)
    # PKG-125 C3, added failing conditions (reject-only): (a) digits and percent signs in
    # one ordered sequence (R: every folded `%`; L: every token `\%`); (b) an L item that
    # folds to `%` and is not the token `\%`; (c) U+2030 / U+2031 / U+066A anywhere
    if _digits(f_r) != _digits(f_l) or f_r.count("%") != T.count("\\%") or "%" in T \
            or _number_seq(f_r, "%") != _number_seq(f_l, "\\%") \
            or "%" in f_l \
            or any(c in _PERCENT_LIKE for c in r) or any(c in _PERCENT_LIKE for c in latex):
        out.append("number")
    # S4 negation
    strokes_l = sum(1 for t in T if t in NEG_CMD) + sum(
        unicodedata.normalize("NFKD", t).count(_STROKE) for t in T if len(t) == 1)
    # PKG-125 C4, an added failing condition (reject-only): the U+00AC signs of NFKD(R)
    # against the tokens `\neg`, `\lnot` and U+00AC of T
    # PKG-125b C6, an added failing condition (reject-only): U+FFE2 anywhere in L
    if unicodedata.normalize("NFKD", r).count(_STROKE) != strokes_l \
            or unicodedata.normalize("NFKD", r).count(_NOT_SIGN) != sum(
                1 for t in T if t in _NOT_TOKENS) \
            or _FULLWIDTH_NOT in latex:
        out.append("negation")
    # S5 order (L linear only)
    linear = "_" not in T and "^" not in T and not any(t in TWO_D_CMD for t in T)
    if linear and sr.seq != sl.seq:
        out.append("order")
    return out


def strict_class(r: str, latex: str, sr: Skel, sl: Skel) -> str | None:
    """The class of the first rule of S0-S5 that fails, or None when all hold."""
    fails = strict_fails(r, latex, sr, sl)
    return fails[0] if fails else None
