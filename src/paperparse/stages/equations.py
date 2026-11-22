"""Stage `equations`: display equations with VLM LaTeX, validated against the glyphs
(DESIGN §23.3, §20 P8, §12 I8, §23.4 I9).

Detection is not done here: an equation is whatever the page-layout pass left with the
final role `equation`; consecutive `equation` blocks joined by a `cont` flag (§21) form
one equation. The blocks keep their text-layer text and stay in the reading flow (I1);
the model's LaTeX is stored only in `Equation.latex`, labelled `latex_source="vlm"`, and
checked loosely against the text-layer glyphs (`validated`). The check is deliberately
loose: it only has to reject an unrelated formula.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import NamedTuple

from paperparse.context import ParseContext
from paperparse.geometry import union
from paperparse.llm import (CacheMiss, LLMBadOutput, LLMError, LLMTruncated, LLMUnavailable,
                            concurrency)
from paperparse.llm.concurrency import ChatRequest
from paperparse.llm.prompts import equations as prompt
from paperparse.model import Block, Equation
from paperparse.pdf.render import render_crop
from paperparse.textnorm import squash

NAME = "equations"

__all__ = [
    "NAME",
    "equation_groups",
    "split_number",
    "line_number",
    "line_tokens",
    "NumberToken",
    "find_number",
    "rows_eligible",
    "glyph_bag",
    "latex_to_glyph_bag",
    "math_similarity",
    "clean_latex",
    "vlm_role",
    "run",
]

ROLE = "equation"
ROWS_KEY = "equations_rows"  # `prompt_versions` key of the rows prompt (number_rows on)

NUMBER_RE = re.compile(r"\(\s*((?:[A-Z]\.)?\d+(?:\.\d+)*[a-z]?)\s*\)\s*$")

# ---------------------------------------------------------------- glyph bags

# Generic LaTeX command -> glyph a PDF shows for it. Greek variants map to their own code
# points; NFKC (applied afterwards) folds e.g. ϵ/ε, ϕ/φ, ϑ/θ together on both sides.
_GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ϵ",
    "varepsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "ϑ",
    "iota": "ι", "kappa": "κ", "varkappa": "ϰ", "lambda": "λ", "mu": "μ", "nu": "ν",
    "xi": "ξ", "omicron": "ο", "pi": "π", "varpi": "ϖ", "rho": "ρ", "varrho": "ϱ",
    "sigma": "σ", "varsigma": "ς", "tau": "τ", "upsilon": "υ", "phi": "ϕ", "varphi": "φ",
    "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π",
    "Sigma": "Σ", "Upsilon": "Υ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}
_SYMBOLS = {
    "sum": "∑", "prod": "∏", "int": "∫", "infty": "∞", "partial": "∂", "nabla": "∇",
    "cdot": "·", "times": "×", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥",
    "neq": "≠", "ne": "≠", "approx": "≈", "in": "∈", "to": "→", "rightarrow": "→",
    "sqrt": "√",
}
LATEX_GLYPHS: dict[str, str] = {**_GREEK, **_SYMBOLS}

# Upright operator names whose letters appear in the PDF.
NAMED_OPERATORS = frozenset({
    "log", "ln", "lg", "exp", "max", "min", "arg", "argmax", "argmin", "sin", "cos",
    "tan", "cot", "sec", "csc", "sinh", "cosh", "tanh", "arcsin", "arccos", "arctan",
    "lim", "liminf", "limsup", "sup", "inf", "det", "dim", "ker", "deg", "gcd", "Pr",
    "hom", "mod", "bmod", "pmod",
})

_KEPT_SYMBOLS = frozenset(_SYMBOLS.values())
# Glyph spellings that differ between fonts and LaTeX output, folded on both sides.
_EQUIV = str.maketrans({"⋅": "·", "∙": "·", "⊤": "T"})

_CMD_RE = re.compile(r"\\([A-Za-z]+)\*?|\\.")
# Commands whose braced argument is layout, not shown glyphs (environment names, column
# specs, spacing, colours, labels): removed together with the argument.
_NON_GLYPH_ARG_RE = re.compile(
    r"\\begin\{(?:array|subarray|tabular|alignat)\*?\}\{[^{}]*\}"
    r"|\\(?:begin|end)\{[A-Za-z]+\*?\}"
    r"|\\(?:hspace|vspace|label|tag|color|textcolor)\*?\{[^{}]*\}")


def _keep(ch: str) -> bool:
    return ch.isalnum() or ch in _KEPT_SYMBOLS


def glyph_bag(text: str) -> Counter[str]:
    """Multiset of letters, digits and mapped math symbols of text-layer glyphs (NFKC)."""
    s = unicodedata.normalize("NFKC", text).translate(_EQUIV)
    return Counter(ch for ch in s if _keep(ch))


def _latex_sub(m: re.Match[str]) -> str:
    name = m.group(1)
    if name is None:  # escaped char such as \, \; \{ \\ -> nothing shown
        return " "
    if name in LATEX_GLYPHS:
        return " " + LATEX_GLYPHS[name] + " "
    if name in NAMED_OPERATORS:
        return " " + name + " "
    if name in ("top", "intercal"):
        return " T "
    if name == "ell":
        return " l "
    # any other command (\mathrm, \text, \operatorname, \frac, \left, \mathbb, ...) is
    # dropped; its braced arguments stay and contribute their letters
    return " "


def latex_to_glyph_bag(latex: str) -> Counter[str]:
    """Glyph bag of LaTeX: commands removed except the fixed glyph table and named operators."""
    s = unicodedata.normalize("NFKC", latex)
    s = _NON_GLYPH_ARG_RE.sub(" ", s)
    s = _CMD_RE.sub(_latex_sub, s)
    return glyph_bag(s)


def math_similarity(latex: str, glyphs: str) -> float:
    """Multiset Jaccard of the two glyph bags (0.0 when either is empty)."""
    a, b = latex_to_glyph_bag(latex), glyph_bag(glyphs)
    union_n = sum((a | b).values())
    if not a or not b or union_n == 0:
        return 0.0
    return sum((a & b).values()) / union_n


# ---------------------------------------------------------------- text helpers

def split_number(text: str) -> tuple[str, str | None]:
    """(body, number) with a trailing equation number such as "(3)", "(12a)", "(A.3)"."""
    m = NUMBER_RE.search(text)
    if m is None:
        return text, None
    return text[:m.start()].rstrip(), m.group(1)


class NumberToken(NamedTuple):
    """One line-end equation-number match of a display: offsets in the display's
    `glyphs` (`" ".join(b.text for b in blocks)`), the captured number, the block's page."""

    start: int
    end: int
    number: str
    page: int


def line_tokens(blocks: list[Block]) -> list[NumberToken]:
    """Every `NUMBER_RE` match anchored at the end of a text-layer line of `blocks`, in
    reading order (the candidate tokens of the display)."""
    hits: list[NumberToken] = []
    off = 0
    for b in blocks:
        t = b.text
        starts = b.line_starts
        for i, s in enumerate(starts):
            e = starts[i + 1] if i + 1 < len(starts) else len(t)
            if e <= s:
                continue  # an empty raw line
            m = NUMBER_RE.search(t, s, e)
            if m is not None:
                hits.append(NumberToken(off + m.start(), off + m.end(), m.group(1), b.page))
        off += len(t) + 1
    return hits


def _remove_spans(glyphs: str, spans: list[tuple[int, int]]) -> str:
    """`glyphs` with each (start, end) span removed once (spans do not overlap)."""
    out = glyphs
    for s, e in sorted(spans, reverse=True):
        head, tail = out[:s].rstrip(), out[e:].strip()
        out = f"{head} {tail}" if tail else head
    return out


def line_number(blocks: list[Block], glyphs: str) -> tuple[str, str | None, int]:
    """(body, number, matching lines): `NUMBER_RE` anchored at the end of each text-layer
    line of `blocks` (reading order) instead of the end of `glyphs`.

    An equation number is set flush at the margin of its row, so its token ends a text
    line; the order in which a PDF stores the other glyphs of the display (sub- and
    superscripts of a lower line after the number) is arbitrary. `glyphs` is
    `" ".join(b.text for b in blocks)`. The number of the last matching line wins; the
    body is `glyphs` with that one token removed. No matching line -> (glyphs, None, 0).
    """
    hits = line_tokens(blocks)
    if not hits:
        return glyphs, None, 0
    last = hits[-1]
    return _remove_spans(glyphs, [(last.start, last.end)]), last.number, len(hits)


def find_number(blocks: list[Block], glyphs: str, anchor: str) -> tuple[str, str | None]:
    """(body, number) of a display under `equations.number_anchor`."""
    if anchor == "line_end":
        body, number, _ = line_number(blocks, glyphs)
        return body, number
    return split_number(glyphs)


_WRAPPERS = [
    re.compile(r"^\$\$(.*)\$\$$", re.S),
    re.compile(r"^\$(.*)\$$", re.S),
    re.compile(r"^\\\[(.*)\\\]$", re.S),
    re.compile(r"^\\\((.*)\\\)$", re.S),
    re.compile(r"^\\begin\{(equation\*?|align\*?)\}(.*)\\end\{\1\}$", re.S),
]
_TRAILING_TAG_RE = re.compile(r"\\tag\*?\{[^{}]*\}\s*$")
_TRAILING_NUM_RE = re.compile(
    r"(?:^|\s|\\q?quad|~|\\,|\\;)\s*\(\s*(?:[A-Z]\.)?\d+(?:\.\d+)*[a-z]?\s*\)\s*$")
_LABEL_RE = re.compile(r"\\label\{[^{}]*\}|\\nonumber\b|\\notag\b")


def clean_latex(s: str) -> str:
    """Strip math delimiters, equation/align wrappers and a trailing tag or "(n)"."""
    s = _LABEL_RE.sub("", s).strip()
    while True:
        prev = s
        for rx in _WRAPPERS:
            m = rx.match(s)
            if m is not None:
                s = m.group(m.lastindex or 1).strip()
        s = _TRAILING_TAG_RE.sub("", s).strip()
        m = _TRAILING_NUM_RE.search(s)
        if m is not None:
            s = s[:m.start()].strip()
        s = re.sub(r"(\\q?quad|~|\\,|\\;)+$", "", s).strip()
        if s == prev:
            return s


# ---------------------------------------------------------------- grouping

def _page_sequence(ctx: ParseContext, page: int) -> list[str]:
    """Flow ids of `page`: `ctx.page_order`, else the rule order (pages without a VLM order)."""
    if page in ctx.page_order:
        return ctx.page_order[page]
    return ctx.rule_order.get(page, [])


def equation_groups(ctx: ParseContext) -> list[list[Block]]:
    """Display equations in flow order: `equation` blocks, pieces joined by `ctx.cont`.

    A `cont` block joins the group of the preceding `equation` block on its page; the first
    `equation` block of a page joins the last group of the previous page. Any other block
    starts a new group.
    """
    doc = ctx.doc
    assert doc is not None
    groups: list[list[Block]] = []
    for pg in doc.pages:
        first_on_page = True
        for bid in _page_sequence(ctx, pg.index):
            b = doc.block(bid)
            if b.role != ROLE:
                continue
            prev = groups[-1][-1] if groups else None
            joins = bool(ctx.cont.get(bid)) and prev is not None and (
                prev.page == b.page if not first_on_page else prev.page == b.page - 1)
            if joins:
                groups[-1].append(b)
            else:
                groups.append([b])
            first_on_page = False
    return groups


# ---------------------------------------------------------------- stage

def vlm_role(group: list[Block]) -> bool:
    """True when the VLM gave the group its `equation` role (`role_source == "vlm"`,
    which covers `hybrid` pages where the VLM won). Rule-only guesses (rule-fallback
    pages, no-LLM runs, rules winning under `hybrid`) get no LaTeX call."""
    return any(b.role_source == "vlm" for b in group)


class _Stop(Exception):
    """The LLM became unavailable; no further calls in this stage."""


def latex_request(png: bytes, attempt: int) -> ChatRequest:
    """The LaTeX request of one equation crop (the one builder of the serial call and the
    prefetch plan)."""
    return ChatRequest(prompt.build_messages(png, retry=attempt > 0), stage=NAME,
                       prompt_version=prompt.VERSION, think=False,
                       max_tokens=prompt.max_tokens, temperature=0.0,
                       json_schema=prompt.schema(), attempt=attempt)


def rows_request(png: bytes, attempt: int) -> ChatRequest:
    """The rows request of one eligible display crop (`equations.number_rows`; the one
    builder of the serial call and the prefetch plan)."""
    return ChatRequest(prompt.build_rows_messages(png, retry=attempt > 0), stage=NAME,
                       prompt_version=prompt.ROWS_VERSION, think=False,
                       max_tokens=prompt.rows_max_tokens, temperature=0.0,
                       json_schema=prompt.rows_schema(), attempt=attempt)


def _one_page(group: list[Block]) -> bool:
    return len({b.page for b in group}) == 1


def rows_eligible(group: list[Block], tokens: list[NumberToken]) -> bool:
    """A display is read row by row when all its blocks lie on one page (the crop shows
    the whole display) and its text layer ends at least two lines with a number token."""
    return _one_page(group) and len(tokens) >= 2


def _group_box(group: list[Block]) -> tuple:
    first = group[0]
    return union(*(b.bbox for b in group if b.page == first.page))


def _crop(ctx: ParseContext, page: int, bbox_page: tuple) -> bytes:
    dpi = ctx.config.equation_dpi
    png, _, _, _ = concurrency.render_memo(
        ctx, ("crop", page, tuple(bbox_page), dpi),
        lambda: render_crop(ctx.pdf_path, page, bbox_page, dpi=dpi))
    return png


def _prefetch(ctx: ParseContext, groups: list[list[Block]]) -> None:
    """One wave: the attempt-0 request of every VLM-role equation group (only when the
    client prefetches; no side effects)."""
    if not concurrency.active(ctx.llm):
        return
    assert ctx.llm is not None
    rows = ctx.config.equations.number_rows
    reqs = []
    for group in groups:
        if not vlm_role(group):
            continue
        build = (rows_request if rows and rows_eligible(group, line_tokens(group))
                 else latex_request)
        try:
            reqs.append(build(_crop(ctx, group[0].page, _group_box(group)), 0))
        except ValueError:
            continue
    ctx.llm.prefetch(reqs)


def _ask(ctx: ParseContext, png: bytes, attempt: int) -> str | None:
    """Cleaned LaTeX of one call; None on bad output. Raises `_Stop` when unavailable."""
    assert ctx.llm is not None
    req = latex_request(png, attempt)
    try:
        res = ctx.llm.chat(req.messages, **req.kwargs())
    except LLMUnavailable as e:
        raise _Stop(str(e)) from e
    except (LLMError, CacheMiss):
        return None
    latex = res.parsed.get("latex") if isinstance(res.parsed, dict) else None
    if not isinstance(latex, str):
        return None
    return clean_latex(latex)


def _transcribe(ctx: ParseContext, eq: Equation, body: str, bbox_page: tuple) -> bool:
    """Fill `eq.latex` & co. from the VLM. Returns True when an answer was obtained.

    Raises `_Stop` when the LLM is unavailable before any answer for this equation.
    """
    cfg = ctx.config
    try:
        png = _crop(ctx, eq.page, bbox_page)
    except ValueError as e:
        ctx.diag("warn", "equation_latex_failed", f"{eq.id}: crop failed ({e})",
                 stage=NAME, page=eq.page, block_id=eq.block_id)
        return False
    answers: list[tuple[float, str]] = []
    for attempt in (0, 1):
        if attempt == 1 and (not cfg.equations.retry or not answers
                             or answers[-1][0] >= cfg.equations.min_validation):
            break  # retry only an answer that failed validation
        try:
            latex = _ask(ctx, png, attempt)
        except _Stop:
            if not answers:
                raise
            break
        if latex:
            answers.append((math_similarity(latex, body), latex))
    if not answers:
        ctx.diag("warn", "equation_latex_failed",
                 f"{eq.id}: no usable LaTeX from the VLM", stage=NAME, page=eq.page,
                 block_id=eq.block_id)
        return False
    score, latex = max(answers, key=lambda a: a[0])  # first answer wins ties
    eq.latex, eq.latex_source = latex, "vlm"
    eq.validation_score = round(score, 4)
    eq.validated = score >= cfg.equations.min_validation
    if not eq.validated:
        ctx.diag("warn", "equation_unvalidated",
                 f"{eq.id}: LaTeX does not match the text-layer glyphs "
                 f"(score {score:.2f} < {cfg.equations.min_validation:g}); kept, flagged",
                 stage=NAME, page=eq.page, block_id=eq.block_id)
    return True


# ---------------------------------------------------------------- rows (PKG-66)

@dataclass
class _RowsAnswer:
    """One usable rows answer: cleaned row LaTeX, the confirmed number of each row (the
    token's captured text) or None, the numbers dropped with their reason, the score."""

    rows: list[str]
    numbers: list[str | None]
    dropped: list[tuple[str, str]] = field(default_factory=list)  # (VLM number, reason)
    score: float = 0.0

    @property
    def k(self) -> int:
        return sum(1 for n in self.numbers if n is not None)


def _strip_number(s: str) -> str:
    """A VLM number without one enclosing pair of () or [] and surrounding whitespace."""
    s = s.strip()
    if len(s) >= 2 and s[0] + s[-1] in ("()", "[]"):
        s = s[1:-1].strip()
    return s


def _confirm(raw: list[tuple[str, str | None]], tokens: list[NumberToken],
             glyphs: str) -> _RowsAnswer:
    """Confirm each returned number, in row order, as one unused candidate token of the
    display; score the rows against the glyphs without the confirmed tokens."""
    used: set[int] = set()
    rows: list[str] = []
    numbers: list[str | None] = []
    dropped: list[tuple[str, str]] = []
    for latex, number in raw:
        rows.append(clean_latex(latex))
        want = squash(_strip_number(number)) if number is not None else ""
        if not want:
            numbers.append(None)
            continue
        equal = [i for i, t in enumerate(tokens) if squash(t.number) == want]
        free = [i for i in equal if i not in used]
        if len(free) == 1:
            used.add(free[0])
            numbers.append(tokens[free[0]].number)
            continue
        dropped.append((number, "no_token" if not equal else
                        "ambiguous" if free else "used"))
        numbers.append(None)
    body = _remove_spans(glyphs, [(tokens[i].start, tokens[i].end) for i in used])
    ans = _RowsAnswer(rows, numbers, dropped)
    ans.score = math_similarity(_join_rows(rows), body)
    return ans


def _join_rows(rows: list[str]) -> str:
    rows = [r for r in rows if r]
    if len(rows) <= 1:
        return rows[0] if rows else ""
    return "\\begin{aligned} " + " \\\\ ".join(rows) + " \\end{aligned}"


def _ask_rows(ctx: ParseContext, png: bytes, attempt: int
              ) -> tuple[list[tuple[str, str | None]] | None, str]:
    """(rows as (latex, number), "") of one rows call, or (None, why) when there is no
    parsed answer. Raises `_Stop` when unavailable."""
    assert ctx.llm is not None
    req = rows_request(png, attempt)
    try:
        res = ctx.llm.chat(req.messages, **req.kwargs())
    except LLMUnavailable as e:
        raise _Stop(str(e)) from e
    except LLMTruncated:
        return None, "truncated"
    except LLMBadOutput as e:
        return None, f"unparsable ({type(e).__name__})"
    except (LLMError, CacheMiss) as e:
        return None, f"missing ({type(e).__name__})"
    rows = res.parsed.get("rows") if isinstance(res.parsed, dict) else None
    if not isinstance(rows, list):
        return None, "unparsable"
    out: list[tuple[str, str | None]] = []
    for r in rows:
        if not isinstance(r, dict) or not isinstance(r.get("latex"), str) or not (
                r.get("number") is None or isinstance(r.get("number"), str)):
            return None, "unparsable"
        out.append((r["latex"], r.get("number")))
    if not out:
        return None, "no rows"
    return out, ""


def _rows_answer(ctx: ParseContext, eq: Equation, tokens: list[NumberToken],
                 bbox_page: tuple) -> tuple[_RowsAnswer | None, str]:
    """The kept rows answer (R6) or (None, reason for the fallback)."""
    cfg = ctx.config.equations
    try:
        png = _crop(ctx, eq.page, bbox_page)
    except ValueError as e:
        return None, f"crop failed ({e})"
    raw, why = _ask_rows(ctx, png, 0)
    if raw is None:
        return None, why
    first = _confirm(raw, tokens, eq.glyphs)
    if first.k == 0:
        reasons = Counter(r for _, r in first.dropped)
        detail = ", ".join(f"{r} {n}" for r, n in sorted(reasons.items()))
        return None, (f"no confirmed number ({len(first.dropped)} returned"
                      f"{'; ' + detail if detail else ''})")
    if not cfg.retry or first.score >= cfg.min_validation:
        return first, ""
    try:
        raw1, _ = _ask_rows(ctx, png, 1)
    except _Stop:
        return first, ""
    if raw1 is None:
        return first, ""
    second = _confirm(raw1, tokens, eq.glyphs)
    if second.k == 0 or second.score <= first.score:
        return first, ""  # first wins ties
    return second, ""


def _rows_records(ctx: ParseContext, eq: Equation, ans: _RowsAnswer) -> list[Equation]:
    """One record per confirmed number: each ends at its numbered row, rows after the last
    numbered row join the last record."""
    min_v = ctx.config.equations.min_validation
    parts: list[tuple[list[str], str]] = []
    pending: list[str] = []
    for latex, number in zip(ans.rows, ans.numbers):
        pending.append(latex)
        if number is not None:
            parts.append((pending, number))
            pending = []
    if pending:
        parts[-1] = (parts[-1][0] + pending, parts[-1][1])
    base = int(eq.id.split("-")[1])
    group_id = eq.id if len(parts) > 1 else None
    validated = ans.score >= min_v
    out = []
    for i, (rows, number) in enumerate(parts):
        latex = _join_rows(rows)
        out.append(eq.model_copy(update={
            "id": f"eq-{base + i:03d}", "number": number,
            "latex": latex or None, "latex_source": "vlm" if latex else None,
            "validation_score": round(ans.score, 4), "validated": validated and bool(latex),
            "group_id": group_id}))
    for number, reason in ans.dropped:
        ctx.diag("info", "equation_number_unconfirmed",
                 f"{eq.id}: number {number!r} read by the VLM is not a line-end token of "
                 f"the display (reason={reason}); its row is left unnumbered",
                 stage=NAME, page=eq.page, block_id=eq.block_id)
    if not validated:
        ids = ", ".join(r.id for r in out)
        ctx.diag("warn", "equation_unvalidated",
                 f"{ids}: LaTeX does not match the text-layer glyphs "
                 f"(score {ans.score:.2f} < {min_v:g}); kept, flagged",
                 stage=NAME, page=eq.page, block_id=eq.block_id)
    return out


def run(ctx: ParseContext) -> None:
    doc = ctx.doc
    assert doc is not None
    llm_live = ctx.llm is not None
    rows_on = ctx.config.equations.number_rows
    if llm_live:
        ctx.prompt_versions[NAME] = prompt.VERSION
        if rows_on:
            ctx.prompt_versions[ROWS_KEY] = prompt.ROWS_VERSION
    answered = False
    skipped: dict[int, int] = {}  # page -> rule-only equations left without a LaTeX call
    doc.equations = []
    groups = equation_groups(ctx)
    if llm_live:
        _prefetch(ctx, groups)
    for group in groups:
        first = group[0]
        for a, b in zip(group, group[1:]):
            a.continues_to = b.id  # later stages treat the pieces as one unit
        bbox = _group_box(group)
        glyphs = " ".join(b.text for b in group)
        body, number = find_number(group, glyphs, ctx.config.equations.number_anchor)
        eq = Equation(id=f"eq-{len(doc.equations) + 1:03d}", page=first.page, bbox=bbox,
                      block_id=first.id, number=number, glyphs=glyphs, latex=None,
                      latex_source=None, validation_score=None, validated=False)
        doc.equations.append(eq)
        if not llm_live:
            continue
        if not vlm_role(group):
            skipped[eq.page] = skipped.get(eq.page, 0) + 1
            continue
        tokens = line_tokens(group) if rows_on else []
        try:
            if rows_on and rows_eligible(group, tokens):
                ans, why = _rows_answer(ctx, eq, tokens, bbox)
                if ans is not None:
                    doc.equations[-1:] = _rows_records(ctx, eq, ans)
                    answered = True
                    continue
                ctx.diag("info", "equation_rows_fallback",
                         f"{eq.id}: rows answer not usable ({why}); one record as without "
                         f"number_rows", stage=NAME, page=eq.page, block_id=eq.block_id)
            elif len(tokens) >= 2:  # blocks on more than one page
                pages = sorted({b.page for b in group})
                ctx.diag("info", "equation_rows_cross_page",
                         f"{eq.id}: display spans pages {pages} with {len(tokens)} line-end "
                         f"number tokens; the crop shows page {first.page} only, rows not "
                         f"requested", stage=NAME, page=eq.page, block_id=eq.block_id)
            answered |= _transcribe(ctx, eq, body, bbox)
        except _Stop as e:
            llm_live = False
            ctx.diag("warn", "equations_llm_unavailable",
                     f"LLM unavailable ({str(e)[:120]}); no LaTeX for {eq.id} and later "
                     f"equations", stage=NAME, page=eq.page, block_id=eq.block_id)
    for page in sorted(skipped):
        n = skipped[page]
        ctx.diag("info", "equation_latex_skipped_rule_role",
                 f"{n} equation{'s' if n != 1 else ''} with a rule-only role: glyphs kept, "
                 f"no LaTeX requested", stage=NAME, page=page)
    ctx.stage_methods[NAME] = ("vlm" if ctx.llm is not None and (answered or not doc.equations)
                               else "rules")
