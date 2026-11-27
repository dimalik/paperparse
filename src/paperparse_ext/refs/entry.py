"""Parse one bibliography entry (raw text as the parser wrote it, Markdown included).

``parse(text) -> {label, arxiv, doi, arxiv_all, id_conflict, doi_truncated, year, year_suffix, title, title_span,
title_rule, authors_head, style}``

- ``label``: the leading entry label (``[12]``, ``12.``, ``(12)``, ``[BCV13]``), stripped before
  everything else; ``style`` = ``numeric`` (a number label) | ``alpha`` (another label) | ``plain``.
- ``arxiv``: new- and old-style ids after ``arXiv:``, ``arXiv preprint arXiv:``, ``arxiv.org/abs/``,
  ``abs/`` (CoRR), normalised by ``lit.ids.norm_arxiv``; else derived from an arXiv DOI.
- ``doi``: ``10.<digits>/…`` (also in ``doi.org/`` links), cut at Markdown link syntax and trailing
  punctuation, normalised by ``lit.ids.norm_doi``. A DOI cut by a break (the raw match ends in
  ``-``/``/``/``_`` and whitespace plus a letter or digit follows, or in ``.`` and whitespace plus a
  DOI-like continuation such as ``2019.116189`` — or anything alphanumeric when the suffix has no
  digit — follows) is dropped (``doi_truncated``).
- ``arxiv_all``: every distinct arXiv id of the entry (explicit, or from an arXiv DOI — the id
  inside ``10.48550/arXiv.<id>`` is that DOI's, not a second one); ``id_conflict``: more than one
  arXiv id or more than one DOI — then ``arxiv`` and ``doi`` are both none and the entry is never
  resolved or stubbed.
- ``year``: the last 4-digit number in 1900–2027 that is not part of an id, DOI, URL or a number
  range (pages); ``year_suffix``: its letter (``2019a`` → ``a``).
- ``title``, tried in order, first hit wins: (1) text inside straight or curly quotes (also
  ``„…“``, ``«…»``, ````…''``) of ≥ 4 words; (2) after ``(YEAR).`` / ``YEAR.`` / ``(YEAR)`` the next
  sentence when it
  is followed by a venue cue (``In``, ``Proceedings``, ``arXiv``, ``Journal``, a capitalised
  italic span, …) or ends the entry, or when the sentence is one italic span (books, reports);
  (3) an author list (capitalised names, initials, particles, ``and``, ``et al.``) ended by ``.``
  (or ``.:``) and then the next sentence; (3b) an author list ended by ``,`` then an italic span of
  ≥ 3 words (AMS style); (4) none. A candidate is refused when it starts with a digit or a venue
  word, holds a URL, looks like an author list, or has fewer than 2 words. ``title_span`` = the
  character offsets of the title in the raw text; ``title`` = that span with Markdown emphasis
  removed and whitespace collapsed; ``title_rule`` = ``quotes`` | ``year`` | ``authors`` |
  ``italic`` | None.
- ``authors_head``: the first author's surname (``lit.ids.surname`` of the leading author), lower
  case, ASCII-folded.

Pure and deterministic; standard library only.
"""

from __future__ import annotations

import re

from ..lit.ids import derived_ids, norm_arxiv, norm_doi, surname, title_key

__all__ = ["parse", "YEAR_MIN", "YEAR_MAX", "STYLES"]

YEAR_MIN, YEAR_MAX = 1900, 2027
STYLES = ("numeric", "alpha", "plain")

_LABEL = re.compile(r"^\s*(?:[-*•]\s+)?"
                    r"(?:\[\s*([^\]\s][^\]]{0,24}?)\s*\]|\(\s*(\d{1,4})\s*\)|(\d{1,4})[.)](?=\s))\s*")
_ARXIV = re.compile(
    r"(?i)(?:arxiv\s*[:.]?\s*(?:e-?prints?\s*,?\s*)?(?:preprint\s*,?\s*)?(?:arxiv\s*[:.]?\s*)?|arxiv\.org/(?:abs|pdf)/|"
    r"(?<![\w/])abs/)((?:\d{4}\.\d{4,5}|[a-z][a-z\-]*(?:\.[a-z]{2})?/\d{7})(?:v\d+)?)(?![\d])")
_DOI = re.compile(r"(?i)(?<![\w.])10\.\d{4,9}/[^\s\"<>]+")
_URL = re.compile(r"(?i)(?:https?://|www\.)[^\s)\]>]+|\]\([^)]*\)")
_RANGE = re.compile(r"\d+\s*[-–—]\s*\d+")
_YEAR = re.compile(r"(?<![\d.])(19\d\d|20[0-2]\d)([a-z])?(?![\da-zA-Z])")
_SPACE = re.compile(r"\s+")
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")

_QUOTES = (re.compile(r"“([^“”]{6,}?)”"), re.compile(r"„([^„“”]{6,}?)[“”]"), re.compile(r"\"([^\"]{6,}?)\""),
           re.compile(r"``(.{6,}?)''"),
           re.compile(r"‘([^‘’]{6,}?)’(?![^\W_])"), re.compile(r"«([^«»]{6,}?)»"))
_YEAR_HEAD = re.compile(r"(?:\((?:19\d\d|20[0-2]\d)[a-z]?\)[.:]?|(?<![\d.])(?:19\d\d|20[0-2]\d)[a-z]?\.)\s+")
_CUE = re.compile(
    r"\*{0,2}\s?(?:In\b|In:|Proc\b|Proc\.|Proceedings|arXiv|ArXiv|ARXIV|CoRR|Journal|J\.\s|Trans\.|Transactions|"
    r"IEEE\b|ACM\b|"
    r"Advances in|Technical [Rr]eport|Tech\. [Rr]ep|Ph\.? ?D|Master'?s? [Tt]hesis|[Tt]hesis|[Pp]reprint|bioRxiv|"
    r"medRxiv|Habilitationsschrift|Dissertation|Diplomarbeit|Th[eè]se\b|Tesis\b|Retrieved|Available|URL\b|"
    r"\[?https?://|doi:|DOI\b|Springer|Elsevier|Wiley|MIT Press|[A-Z][\w.]* (?:University )?Press|"
    r"\*{1,2}(?:\d{4}\s+)?[A-Z][^*]{0,200}\*)")
# Words a title never starts with (venue, locator and access phrases).
_BAD_START = re.compile(r"(?i)^(?:in\b|in:|proc\b|proceedings\b|pp\.|pages?\b|vol\.|volume\b|no\.|https?:|www\.|"
                        r"retrieved\b|available\b|accessed\b|arxiv\b|doi\b|url\b|technical report|"
                        r"et al\b|and\b|ed(?:s|itors?)?\.?\b|isbn\b)")
_AUTHORISH = re.compile(r"(?:\b[A-Z]\.\s*(?:-?[A-Z]\.\s*)*[A-Z][^\W\d_]+,)|(?:,\s*(?:and|&)\s+[A-Z]\.)|"
                        r"(?:\bet\s+al\b)|(?:^[A-Z][^\W\d_]+,\s+[A-Z]\.)")
_PARTICLES = frozenset({"van", "von", "de", "der", "den", "di", "da", "del", "della", "du", "dos", "la", "le",
                        "ter", "ten", "zu", "y", "bin", "al", "el", "st"})
_TRIM = set(" \t\n\r*_\"“”‘’'`«».,;:")
_TITLE_MAX_WORDS = 40


def _mask(text: str, spans) -> str:
    """``text`` with every span replaced by spaces (offsets kept)."""
    if not spans:
        return text
    chars = list(text)
    for s, e in spans:
        for i in range(s, e):
            chars[i] = " "
    return "".join(chars)


def _clean_doi(raw: str) -> str:
    s = raw.split("](", 1)[0].replace("\\", "")
    for cut in ("[", "]", "*"):
        s = s.split(cut, 1)[0]
    while s and s[-1] in ".,;:'’”":
        s = s[:-1]
    while s.endswith(")") and s.count(")") > s.count("("):
        s = s[:-1]
        while s and s[-1] in ".,;:":
            s = s[:-1]
    return s


def _truncated(text: str, end: int) -> bool:
    """A DOI cut by a line or column break: the raw match ends in ``-``, ``/`` or ``_`` and whitespace
    plus a letter or digit follows, or it ends in ``.`` and whitespace plus a DOI-like continuation
    follows (digits, a separator, more: ``10.1016/j.neuroimage. 2019.116189``, or 5+ digits:
    ``10.1145/3292500.\n3330701.``; a year, a page or a
    back-reference list ``1, 2, 5`` is not one), or any letter or digit when the suffix holds no digit
    at all (``10.1016/j.cell. Epub 2019``). A ``.`` followed by a letter ends a sentence after a
    complete DOI (``10.1137/0330046. URL …`` on the open folds) and is not a cut."""
    tail = text[end:]
    if text[end - 1] in "-/_":
        return bool(re.match(r"\s+[^\W_]", tail))
    if text[end - 1] != ".":
        return False
    suffix = text[:end].split("/", 1)[-1]
    if not any(c.isdigit() for c in suffix):  # "10.1016/j.cell. Epub": a journal prefix only
        return bool(re.match(r"\s+[^\W_]", tail))
    # "2019.116189" or a long digit run "3330701." continues the DOI; "2019.", "12 pages", "1, 2, 5" do not
    return bool(re.match(r"\s+(?:\d+[.\-/_][^\W_]|\d{5,})", tail))


def _ids(text: str) -> dict:
    """``{arxiv, doi, arxiv_all, id_conflict, doi_truncated, spans}``. An arXiv id inside an arXiv DOI
    (``10.48550/arXiv.<id>``) counts as that DOI's id, not as a second id. More than one distinct
    arXiv id (explicit or from a DOI) or more than one DOI → ``id_conflict``: neither is returned."""
    spans: list[tuple[int, int]] = []
    dois: list[str] = []
    doi_spans: list[tuple[int, int]] = []
    truncated = False
    for m in _DOI.finditer(text):
        spans.append(m.span())
        doi_spans.append(m.span())
        if _truncated(text, m.end()):
            truncated = True
            continue
        d = norm_doi(_clean_doi(m.group(0)))
        if d:
            dois.append(d)
    explicit: list[str] = []
    for m in _ARXIV.finditer(text):
        if any(s <= m.start(1) < e for s, e in doi_spans):
            continue  # the id of an arXiv DOI, counted through the DOI
        a, _ = norm_arxiv(m.group(1))
        if a:
            explicit.append(a)
            spans.append(m.span())
    derived = [x for d in dict.fromkeys(dois) if (x := derived_ids({"doi": d}).get("arxiv"))]
    arxiv_all = sorted(set(explicit) | set(derived))
    conflict = len(arxiv_all) > 1 or len(set(dois)) > 1
    return {"arxiv": arxiv_all[0] if len(arxiv_all) == 1 and not conflict else None,
            "doi": dois[0] if len(set(dois)) == 1 and not conflict else None,
            "arxiv_all": arxiv_all, "id_conflict": conflict, "doi_truncated": truncated, "spans": spans}


def _year(masked: str) -> tuple[int | None, str | None]:
    m2 = _mask(masked, [m.span() for m in _RANGE.finditer(masked)])
    best = None
    for m in _YEAR.finditer(m2):
        y = int(m.group(1))
        if YEAR_MIN <= y <= YEAR_MAX:
            best = (y, m.group(2))
    return best if best else (None, None)


def _words(s: str) -> int:
    return len(_WORD.findall(s))


def _trim(text: str, s: int, e: int) -> tuple[int, int]:
    """Shrink ``[s, e)`` over quotes, emphasis, spaces and trailing punctuation; drop a trailing
    ``, YEAR`` / ``(YEAR)``."""
    for _ in range(3):
        while s < e and text[s] in _TRIM:
            s += 1
        while e > s and text[e - 1] in _TRIM:
            e -= 1
        m = re.search(r"(?:,\s*|\s*\()(?:19\d\d|20[0-2]\d)[a-z]?\)?$", text[s:e])
        if m:
            e = s + m.start()
    return s, e


def _render(span_text: str) -> str:
    s = span_text.replace("\\", "")
    s = re.sub(r"\*+|(?<![\w])_+|_+(?![\w])", "", s)
    return _SPACE.sub(" ", s).strip()


def _ok_title(text: str, s: int, e: int, min_words: int) -> bool:
    t = _render(text[s:e])
    if e - s < 6 or not t or _words(t) < min_words or _words(t) > _TITLE_MAX_WORDS:
        return False
    if t.lstrip("([")[:1].isdigit() or _BAD_START.match(t) or "http" in t.lower() or "doi.org" in t.lower():
        return False
    if _AUTHORISH.search(t):
        return False
    return len(title_key(t)) >= 4


def _sentence_end(text: str, i: int, limit: int) -> int | None:
    """First ``.``/``?``/``!`` at or after ``i`` followed by whitespace, ``*`` or the end; a dot after
    a single capital letter (an initial) does not count."""
    j = i
    n = min(len(text), limit)
    while j < n:
        c = text[j]
        if c in ".?!" and (j + 1 == len(text) or text[j + 1].isspace() or text[j + 1] in "*_"):
            if c == "." and j >= 1 and text[j - 1].isupper() and (j < 2 or not text[j - 2].isalpha()):
                j += 1
                continue
            return j
        j += 1
    return None


def _after_space(text: str, j: int) -> int:
    while j < len(text) and (text[j].isspace() or text[j] in "*_" and text[j:j + 2] in ("* ", "_ ")):
        j += 1
    return j


def _title_after(text: str, start: int, *, need_cue: bool, masked: str) -> tuple[int, int] | None:
    """The sentence that starts at ``start``: ``(s, e)`` when it qualifies."""
    start = _after_space(text, start)
    if start >= len(text):
        return None
    # one italic span = the whole sentence (APA books and reports, LNCS)
    m = re.match(r"\*{1,2}([^*]{6,}?)\*{1,2}(?=\s*[.,(]|\s*$)", text[start:])
    if m and _words(m.group(1)) >= 2:
        return start + m.start(1), start + m.end(1)
    j, first_q = start, None
    for _ in range(3):
        end = _sentence_end(masked, j, start + 400)
        if end is None:
            break
        nxt = _after_space(text, end + 1)
        if nxt >= len(text.rstrip()) or _CUE.match(text, nxt):
            return start, end + (1 if text[end] in "?!" else 0)
        if text[end] == ".":
            return None if need_cue else (start, end)
        first_q = end + 1 if first_q is None else first_q
        j = end + 1  # a title may hold "?" or "!" ("Do you need …? Text …", "Yahoo! Learning …")
    if first_q is not None and not need_cue:
        return start, first_q
    return None


_UPPER = "A-ZÀ-ÖØ-ÞА-ЯЁ"
_INITIAL = re.compile(rf"(?:(?:[{_UPPER}]|Th|Ch|Sh|Ph)\.-?){{0,3}}(?:[{_UPPER}]|Th|Ch|Sh|Ph)\.$")
_TOKEN = re.compile(r"\S+")


def _is_name(tok: str) -> bool:
    if _INITIAL.match(tok.strip("*_,;:()")):
        return True
    t = tok.strip("*_,;:()").rstrip(".")
    if not t:
        return False
    if t in _PARTICLES or t in ("and", "&", "et", "al", "al.", "Jr", "Sr", "II", "III", "IV"):
        return True
    t = t.replace("’", "'")
    return bool(re.fullmatch(r"[^\W\d_](?:[^\W\d_]|['\-.])*", t)) and t[0].isupper() and (
        not t.isupper() or len(t) <= 8)


def _bare(tok: str) -> str:
    return tok.strip("*_")


def _initial(tok: str) -> bool:
    return bool(_INITIAL.match(_bare(tok).rstrip(",;:")))


def _author_end(text: str, start: int) -> tuple[int, int, str] | None:
    """``(end_of_authors, start_of_next, kind)`` where ``kind`` is ``"."`` or ``","`` (AMS).

    Two name orders: *surname first* (``Kingma, D. P. and Welling, M.``: the first token ends with a
    comma and the second is an initial) ends at an initial that is not followed by more of the list
    (another initial, ``and``, ``et al.``, or ``Surname,`` + initial); *given name first*
    (``Y. Bengio, P. Simard, and P. Frasconi.``) ends at the first full word followed by ``.``."""
    toks = [(m.start(), m.end(), m.group(0)) for m in _TOKEN.finditer(text, start)][:80]
    if not toks:
        return None
    surname_first = len(toks) > 1 and _bare(toks[0][2]).endswith(",") and _initial(toks[1][2])
    names = 0
    for i, (s, e, tok) in enumerate(toks):
        core = _bare(tok)
        nxt = toks[i + 1][2] if i + 1 < len(toks) else ""
        nxt2 = toks[i + 2][2] if i + 2 < len(toks) else ""
        if not _is_name(tok):
            return None
        word = core.rstrip(",;:").rstrip(".")
        if word and word[0].isupper() and word not in ("Jr", "Sr"):
            names += 1
        if not names:
            if core.endswith((".", ",", ":")):
                return None
            continue
        if core.endswith(".:"):  # LNCS: "Gomez, A.: Title"
            return e - 2, e, "."
        if core.endswith(",") and nxt.startswith("*") and not nxt.lstrip("*").lower().startswith("et"):
            return e - 1, e, ","
        if not core.endswith("."):
            continue
        etal = word == "al" and i >= 1 and _bare(toks[i - 1][2]) == "et"
        if etal:  # "et al." closes the list in both orders
            return e, e, "."
        if _initial(core) or word in ("Jr", "Sr"):
            if _goes_on(nxt, nxt2, surname_first):
                continue
            return e, e, "."
        return e - 1, e, "."  # a full word: the list ends here
    return None


def _goes_on(nxt: str, nxt2: str, surname_first: bool) -> bool:
    """After an initial or ``et al.``: does the author list go on?"""
    n = _bare(nxt)
    if not n or n[0].isdigit():
        return False
    if _initial(n) or n in ("and", "&") or n == "et" or n in _PARTICLES:
        return True
    if not _is_name(nxt):
        return False
    if surname_first:  # the next author is "Surname, I."
        return n.endswith(",") and (_initial(nxt2) or _bare(nxt2)[:1].isupper() and _bare(nxt2).endswith((",", ".")))
    return True  # given name first: the list never ends at an initial


def _authors_head(text: str, start: int, end: int | None) -> str | None:
    seg = text[start:end if end is not None else len(text)]
    seg = re.split(r",|;|\s(?:and|&)\s|\s\(|:\s", seg, maxsplit=1)[0]
    seg = re.sub(r"\*?et\s+al\.?\*?", " ", seg).replace("*", " ")
    toks = seg.split()
    if not toks or len(toks) > 6 or any(c.isdigit() for c in seg):
        return None
    return surname([" ".join(toks)])


def _label(text: str) -> tuple[str | None, int]:
    m = _LABEL.match(text)
    if not m:
        return None, 0
    lab = next(g for g in m.groups() if g is not None)
    return lab, m.end()


def parse(text) -> dict:
    """See the module docstring."""
    text = text if isinstance(text, str) else ("" if text is None else str(text))
    label, off = _label(text)
    style = "plain" if label is None else ("numeric" if label.isdigit() else "alpha")
    ids = _ids(text)
    masked = _mask(text, ids["spans"] + [m.span() for m in _URL.finditer(text)])
    year, suffix = _year(masked[off:])
    out = {"label": label, "arxiv": ids["arxiv"], "doi": ids["doi"], "arxiv_all": ids["arxiv_all"],
           "id_conflict": ids["id_conflict"], "doi_truncated": ids["doi_truncated"], "year": year,
           "year_suffix": suffix, "title": None, "title_span": None, "title_rule": None, "authors_head": None,
           "style": style}
    span, rule, a_end = None, None, None
    # (1) quotes
    for rx in _QUOTES:
        for m in rx.finditer(masked, off):
            s, e = _trim(text, m.start(1), m.end(1))
            if _words(text[s:e]) >= 4 and _ok_title(text, s, e, 4):
                span, rule = (s, e), "quotes"
                a_end = m.start()
                break
        if span:
            break
    # (2) after the year
    if span is None:
        m = _YEAR_HEAD.search(masked, off)
        if m and m.start() - off <= 400:
            got = _title_after(text, m.end(), need_cue=True, masked=masked)
            a_end = m.start()
            if got:
                s, e = _trim(text, *got)
                if _ok_title(text, s, e, 2):
                    span, rule = (s, e), "year"
    # (3) author list, then the next sentence (or an italic span after a comma)
    if span is None:
        ae = _author_end(masked, off)
        if ae:
            end, nxt, kind = ae
            a_end = end if a_end is None else a_end
            if kind == ",":
                m = re.match(r"\s*\*{1,2}([^*]{6,}?)\*{1,2}", text[nxt:])
                if m and _words(m.group(1)) >= 2:
                    s, e = _trim(text, nxt + m.start(1), nxt + m.end(1))
                    if _ok_title(text, s, e, 2):
                        span, rule = (s, e), "italic"
            else:
                got = _title_after(text, nxt, need_cue=False, masked=masked)
                if got:
                    s, e = _trim(text, *got)
                    if _ok_title(text, s, e, 2):
                        span, rule = (s, e), "authors"
    if span is not None:
        out.update(title=_render(text[span[0]:span[1]]), title_span=[span[0], span[1]], title_rule=rule)
    if a_end is None:
        ae = _author_end(masked, off)
        a_end = ae[0] if ae else None
    out["authors_head"] = _authors_head(text, off, a_end)
    return out
