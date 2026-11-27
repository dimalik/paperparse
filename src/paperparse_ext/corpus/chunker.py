"""Turn one parser output JSON (``paperparse-chandra/1``) into retrieval records.

Pure and deterministic; standard library only (table rows read HTML grids through
``chandra.htmlmd.table_grid``, imported only when a table has HTML). The only parser-specific
knowledge is the accepted schema name and the role names below, so another recogniser that writes
the same JSON shape can be added to ``SCHEMAS``.

``chunk_paper(doc)`` gives the five base kinds (``BASE_KINDS``); its output with the defaults is
byte-identical to the chunker before PKG-20261127-176 (golden test). Options, each one switch:

- ``chunking=ChunkConfig(max_tokens, split_tokens, overlap)`` — passage packing (defaults 400 /
  1200 / 0.0 = today); ``overlap`` repeats the trailing whole sentences of the previous passage of
  the same section, up to that share of ``max_tokens``, as the first paragraph of the next one.
- ``rich=RichConfig(...)`` (None = all off) adds records after the base ones, never changing them:
  ``section`` (one per section with own passages: ``title › path`` + the first ≈ 200 estimated
  tokens of its passages in whole sentences + ``Subsections: a; b``), ``context`` on ``table`` /
  ``figure`` records (the passage sentences that mention the object's caption label, ≤
  ``context_chars`` cut at a sentence end), ``table_row`` (one per data row with a numeric cell:
  ``caption | row header | column = value; …``), ``text_forms`` (``nohdr`` = the embedded text
  without the header line; ``hdr_ctx`` = ``text_embed`` + ``Mentioned: <context>``; ``hdr`` is
  ``text_embed`` itself) and, with ``refs`` (the paper's ``refs/`` shard line), ``cite_contexts``:
  records of kind ``cite_context`` that belong to the **cited** paper (``paper_id``) and are
  returned apart from ``chunks``.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass, fields
from html.parser import HTMLParser

__all__ = ["chunk_paper", "est_tokens", "split_sentences", "index_text", "SCHEMAS", "SEP", "KINDS", "BASE_KINDS",
           "RICH_KINDS", "OWN_FTS_KINDS", "RichConfig", "ChunkConfig", "caption_label", "mention_regex",
           "mention_sentences", "table_rows", "TEXT_FORMS"]

SCHEMAS = frozenset({"paperparse-chandra/1"})
SEP = " › "
BASE_KINDS = ("paper", "passage", "table", "equation", "figure")
RICH_KINDS = ("section", "cite_context", "table_row")
KINDS = BASE_KINDS + RICH_KINDS
# kinds with their own FTS table (``cite_fts``, ``row_fts``), never in ``chunk_fts``
OWN_FTS_KINDS = ("cite_context", "table_row")
TEXT_FORMS = ("hdr", "nohdr", "hdr_ctx")  # ``hdr`` = ``text_embed``; the others live in ``text_forms``
RUN_ROLES = frozenset({"paragraph", "list_item", "code", "other"})
CONTEXT_ROLES = frozenset({"paragraph", "list_item"})
MAX_TOKENS = 400
SPLIT_TOKENS = 1200
TABLE_EMBED_ROWS = 30
SECTION_TOKENS = 200
ROW_CAPTION_CHARS = 200
CITE_MAX_SENTENCES = 7  # a merged citation context never spans more sentences than this
MAX_ROWS_PER_TABLE = 10_000

_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_ABSTRACT_HEAD = re.compile(r"^\s*abstract\s*$", re.I)
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}")


_PROTECT = re.compile(r"\$\$.+?\$\$|\$[^$\n]+?\$|`[^`\n]+`", re.S)
_STRONG = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", re.S)
_EM_STAR = re.compile(r"(?<![\w*\\])\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*(?!\*)")
_EM_UND = re.compile(r"(?<![\w\\])_(?=[^\s_])([^_\n]+?)(?<=[^\s_])_(?!\w)")


def index_text(text: str) -> str:
    """The copy of ``text`` that is indexed (FTS) and embedded: Markdown emphasis markers removed
    (``**B**idirectional`` -> ``Bidirectional``), so words split by markup are whole again.
    Maths (``$…$``, ``$$…$$``) and inline code are left untouched. Stored and returned text never
    goes through this function."""
    if "*" not in text and "_" not in text:
        return text
    keep: list[str] = []

    def stash(m):
        keep.append(m.group(0))
        return f"\x00{len(keep) - 1}\x00"

    s = _PROTECT.sub(stash, text)
    for _ in range(3):  # nested emphasis (***x***, **_x_**)
        t = _EM_UND.sub(r"\1", _EM_STAR.sub(r"\1", _STRONG.sub(r"\2", s)))
        if t == s:
            break
        s = t
    return re.sub("\x00(\\d+)\x00", lambda m: keep[int(m.group(1))], s)


def est_tokens(s: str) -> int:
    return math.ceil(len(s) / 4)


def split_sentences(text: str) -> list[str]:
    return _SENT_RE.split(text.strip())


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _header(title: str, path: list[str], label: str | None = None) -> str:
    parts = [p for p in [title, *path] if p]
    if label:
        parts.append(label)
    return SEP.join(parts)


def _split_long(text: str, limit: int = MAX_TOKENS) -> list[str]:
    """Split at sentence ends into pieces of at most ``limit`` estimated tokens."""
    pieces: list[str] = []
    cur = ""
    for s in split_sentences(text):
        while est_tokens(s) > limit:  # one sentence longer than the limit: cut by characters
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(s[: limit * 4])
            s = s[limit * 4:].lstrip()
        if not s:
            continue
        cand = f"{cur} {s}" if cur else s
        if est_tokens(cand) <= limit:
            cur = cand
        else:
            pieces.append(cur)
            cur = s
    if cur:
        pieces.append(cur)
    return pieces


def _pack(units: list[tuple[str, dict]], max_tokens: int = MAX_TOKENS,
          split_tokens: int = SPLIT_TOKENS) -> list[list[tuple[str, dict]]]:
    """Pack (text, block) units into groups whose joined text stays <= ``max_tokens``.

    A unit over ``split_tokens`` is split at sentence ends first; a unit between the limits stands
    alone.
    """
    flat: list[tuple[str, dict]] = []
    for text, b in units:
        if est_tokens(text) > split_tokens:
            flat.extend((p, b) for p in _split_long(text, max_tokens))
        else:
            flat.append((text, b))
    groups: list[list[tuple[str, dict]]] = []
    cur: list[tuple[str, dict]] = []
    for u in flat:
        if cur and est_tokens("\n\n".join(t for t, _ in [*cur, u])) > max_tokens:
            groups.append(cur)
            cur = []
        cur.append(u)
    if cur:
        groups.append(cur)
    return groups


# --- options ------------------------------------------------------------------------------------

def _check_int(name: str, v, lo: int, hi: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], not {v!r}")
    return v


@dataclass(frozen=True)
class ChunkConfig:
    """Passage packing (sweep S-C). Defaults = the chunker's output before PKG-176."""
    max_tokens: int = MAX_TOKENS
    split_tokens: int = SPLIT_TOKENS
    overlap: float = 0.0

    def __post_init__(self):
        _check_int("max_tokens", self.max_tokens, 50, 4000)
        _check_int("split_tokens", self.split_tokens, self.max_tokens, 16000)
        o = self.overlap
        if isinstance(o, bool) or not isinstance(o, (int, float)) or not 0.0 <= float(o) <= 0.5:
            raise ValueError(f"overlap must be a number in [0, 0.5], not {o!r}")
        object.__setattr__(self, "overlap", float(o))

    @classmethod
    def from_dict(cls, d) -> "ChunkConfig":
        if d is None:
            return cls()
        if not isinstance(d, dict):
            raise ValueError("chunk options must be an object")
        bad = sorted(set(d) - {f.name for f in fields(cls)})
        if bad:
            raise ValueError(f"unknown chunk option(s) {bad}; known: {[f.name for f in fields(cls)]}")
        return cls(**d)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RichConfig:
    """Rich records (PKG-176; sweeps S-T, S-H). ``RichConfig()`` = all on (the pilot);
    ``RichConfig.off()`` = none (what ``chunk_paper`` does without ``rich``)."""
    section: bool = True
    mention_context: bool = True
    cite_context: bool = True
    table_row: bool = True
    text_forms: bool = True
    row_max_per_table: int = 200
    context_chars: int = 600

    def __post_init__(self):
        for f in ("section", "mention_context", "cite_context", "table_row", "text_forms"):
            if not isinstance(getattr(self, f), bool):
                raise ValueError(f"rich.{f} must be true or false, not {getattr(self, f)!r}")
        _check_int("rich.row_max_per_table", self.row_max_per_table, 1, MAX_ROWS_PER_TABLE)
        _check_int("rich.context_chars", self.context_chars, 50, 10_000)

    @classmethod
    def off(cls) -> "RichConfig":
        return cls(section=False, mention_context=False, cite_context=False, table_row=False, text_forms=False)

    @classmethod
    def from_config(cls, v) -> "RichConfig":
        """``index.json: rich``: absent / null / false = off; true = all on; an object = ``RichConfig``
        with those fields (others at their defaults). Unknown keys and bad values raise ValueError."""
        if v is None or v is False:
            return cls.off()
        if v is True:
            return cls()
        if not isinstance(v, dict):
            raise ValueError("index.json rich must be true, false or an object")
        bad = sorted(set(v) - {f.name for f in fields(cls)})
        if bad:
            raise ValueError(f"unknown rich option(s) {bad}; known: {[f.name for f in fields(cls)]}")
        return cls(**v)

    @property
    def any(self) -> bool:
        return self.section or self.mention_context or self.cite_context or self.table_row or self.text_forms

    def kinds(self) -> tuple[str, ...]:
        """The record kinds this configuration adds."""
        return tuple(k for k, on in (("section", self.section), ("cite_context", self.cite_context),
                                     ("table_row", self.table_row)) if on)

    def as_dict(self) -> dict:
        return asdict(self)


def _table_embed_part(md: str) -> tuple[str, int, bool]:
    lines = [ln for ln in md.strip().splitlines() if ln.strip()]
    sep = next((i for i, ln in enumerate(lines) if _TABLE_SEP.match(ln)), None)
    head, data = (lines[: sep + 1], lines[sep + 1:]) if sep is not None else ([], lines)
    keep = data[:TABLE_EMBED_ROWS]
    return "\n".join(head + keep), len(data), len(data) > TABLE_EMBED_ROWS


# --- rich-record helpers ------------------------------------------------------------------------

_LABEL_NUM = r"(?:[A-Z]\.?[ \t]?\d+|\d+|[IVXLC]+\b)"
_LABEL_WORD = {"table": r"(?:table|tab\.?)", "figure": r"(?:figure|fig\.?)"}
_LABEL_PLURAL = {"table": r"(?:tables|tabs\.?)", "figure": r"(?:figures|figs\.?)"}
_CAPTION_RE = {k: re.compile(rf"^[\W_]*(?i:{w})[\s~]*(?P<n>{_LABEL_NUM})(?!\d)") for k, w in _LABEL_WORD.items()}
_LIST_TOKEN = r"(?:[A-Z]\.?\s?\d+|\d+|[IVXLC]+)(?:[a-z]|\([a-z]\))?"
_ROMAN = re.compile(r"[IVXLC]+")
_MENTION_HINT = re.compile(r"(?i:tab|fig)")


def caption_label(caption: str, kind: str) -> str | None:
    """The object's label from its caption (``Table 3`` / ``Tab. 3`` → ``3``, ``TABLE III`` → ``III``,
    ``Table A.1`` → ``A1``, ``Fig. 2`` → ``2``); None when the caption does not start with one."""
    m = _CAPTION_RE[kind].match(index_text(caption or ""))
    return re.sub(r"[.\s]", "", m.group("n")) if m else None


def mention_regex(kind: str, label: str) -> re.Pattern:
    """Matches a mention of ``<kind> <label>`` in running text with a word boundary: ``Table 3`` /
    ``Tab. 3`` / ``Tables 2 and 3`` / ``Fig. 3a`` / ``Figure 3(b)``, never ``Table 31`` or ``Table 3.1``."""
    if _ROMAN.fullmatch(label):
        num = label
    elif label[:1].isalpha():
        num = re.escape(label[0]) + r"\.?\s?" + re.escape(label[1:])
    else:
        num = re.escape(label)
    word, plural = _LABEL_WORD[kind], _LABEL_PLURAL[kind]
    return re.compile(rf"(?<![\w-])(?:(?i:{word})[\s~]*|(?i:{plural})[\s~]*(?:{_LIST_TOKEN}\s*(?:,|and|&)\s*){{0,6}})"
                      rf"{num}(?:[a-z]|\([a-z]\))?(?![\w]|\.\d)")


_ABBREV_END = re.compile(r"(?:\b(?:figs?|tabs?|eqs?|secs?|refs?|nos?|apps?|e\.g|i\.e|cf|vs|al|resp|approx)\.)$", re.I)


def mention_sentences(md: str) -> list[str]:
    """``split_sentences`` with pieces that end in an abbreviation (``Fig.``, ``Tab.``, ``Eq.``,
    ``et al.``, ``e.g.`` …) joined to the next one, so ``shown in Fig. 1. Alice …`` keeps its label."""
    out: list[str] = []
    for x in split_sentences(md or ""):
        if out and _ABBREV_END.search(out[-1]):
            out[-1] = f"{out[-1]} {x}"
        else:
            out.append(x)
    return [x for x in out if x.strip()]


def _cut_sentences(sents: list[str], limit: int) -> str:
    """Whole sentences joined with a space while the text stays ≤ ``limit`` characters; a sentence
    longer than ``limit`` on its own is skipped, the first one that does not fit ends the text."""
    out = ""
    for x in sents:
        if len(x) > limit:
            continue
        cand = f"{out} {x}" if out else x
        if len(cand) > limit:
            break
        out = cand
    return out


def _tail_sentences(text: str, budget_tokens: int) -> str:
    """The trailing whole sentences of ``text`` within ``budget_tokens`` estimated tokens."""
    if budget_tokens <= 0:
        return ""
    sents = [" ".join(x.split()) for x in split_sentences(text) if x.strip()]
    out: list[str] = []
    for x in reversed(sents):
        if est_tokens(" ".join([x, *out])) > budget_tokens:
            break
        out.insert(0, x)
    return " ".join(out)


_NUM_STRIP = re.compile(r"\\(?:mathbf|textbf|mathrm|textrm|text|bf|boldsymbol|underline|mathit|textit|it)\b|"
                        r"\\(?:dagger|ddagger|star|ast)\b|<su[pb]>.*?</su[pb]>|[\s$*_{}~^†‡§¶]")
_NUM_RE = re.compile(r"[(\[]?[-+−–]?(?:\d+(?:[.,]\d+)*|\.\d+)%?(?:±[-+]?(?:\d+(?:[.,]\d+)*|\.\d+)%?)?[)\]]?"
                     r"[kKMBGx×]?")


def _is_numeric(cell: str) -> bool:
    t = (cell or "").replace("\\pm", "±").replace("+/-", "±").replace("\\%", "%")
    t = _NUM_STRIP.sub("", t)
    return bool(t) and bool(_NUM_RE.fullmatch(t))


def _span(v) -> int:  # as chandra.htmlmd._int
    try:
        return max(1, int(v or 1))
    except (TypeError, ValueError):
        return 1


def _html_grid(html: str) -> tuple[list[list[str]], dict]:
    """``(rows, origin)``: cell texts of ``chandra.htmlmd.table_grid`` and, per position, the
    ``(row, col)`` of the cell that covers it (a span copy points to its origin). The placement
    repeats ``table_grid``'s on the same parse."""
    from ..chandra.htmlmd import soup_of, table_grid  # lazy: BeautifulSoup only when a table has HTML

    rows = table_grid(html)
    t = soup_of(html).find("table")
    origin: dict = {}
    if t is None or not rows:
        return rows, origin
    for r, tr in enumerate(t.find_all("tr")):
        c = 0
        for cell in tr.find_all(["td", "th"], recursive=False):
            while (r, c) in origin:
                c += 1
            rs, cs = _span(cell.get("rowspan")), _span(cell.get("colspan"))
            for dr in range(rs):
                for dc in range(cs):
                    origin[(r + dr, c + dc)] = (r, c)
            c += cs
    return rows, origin


def _pipe_grid(md: str) -> list[list[str]]:
    rows = []
    for ln in (md or "").splitlines():
        st = ln.strip()
        if not st or "|" not in st or _TABLE_SEP.match(st):
            continue
        if st.startswith("|"):
            st = st[1:]
        if st.endswith("|") and not st.endswith("\\|"):
            st = st[:-1]
        rows.append([c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", st)])
    n = max((len(r) for r in rows), default=0)
    return [r + [""] * (n - len(r)) for r in rows]


def table_rows(table: dict, caption: str, limit: int) -> list[tuple[int, str]]:
    """``[(grid row index, text)]`` of a table's data rows (see the module notes): the grid of
    ``html`` (spans expanded) or of the Markdown pipe table; header rows = the rows before the first
    row with a numeric cell (at least one); a data row without a numeric cell is skipped; at most
    ``limit`` rows."""
    html = table.get("html") or ""
    md = table.get("md") or ""
    if "<table" in html.lower():
        grid, origin = _html_grid(html)
    elif "<table" in md.lower():
        grid, origin = _html_grid(md)
    else:
        grid, origin = _pipe_grid(md), {}
    if not grid:
        return []
    width = max(len(r) for r in grid)

    def at(r, c, fill=True):
        o = origin.get((r, c), (r, c))
        if o != (r, c) and not fill:
            return ""
        orow = grid[o[0]] if o[0] < len(grid) else []
        return orow[o[1]] if o[1] < len(orow) else ""

    numeric = [any(_is_numeric(x) for x in row) for row in grid]
    first = next((i for i, v in enumerate(numeric) if v), None)
    if first is None:
        return []
    n_head = max(1, first)
    labels = []
    for c in range(width):
        parts: list[str] = []
        for r in range(n_head):
            x = at(r, c)
            if x and (not parts or parts[-1] != x):
                parts.append(x)
        labels.append(" / ".join(parts))
    cap = " ".join((caption or "").split())[:ROW_CAPTION_CHARS].rstrip()
    out: list[tuple[int, str]] = []
    for r in range(n_head, len(grid)):
        if not numeric[r]:
            continue
        head = at(r, 0)
        vals = []
        for c in range(1, width):
            o = origin.get((r, c), (r, c))
            v = at(r, c) if o[1] == c else ""  # a row span copy carries its value down; a column span copy is empty
            if v:
                vals.append(f"{labels[c]} = {v}" if labels[c] else v)
        if not vals:
            continue
        out.append((r, " | ".join(x for x in (cap, head, "; ".join(vals)) if x)))
        if len(out) >= limit:
            break
    return out


def chunk_paper(doc: dict, *, refs: dict | None = None, rich: RichConfig | None = None,
                chunking: ChunkConfig | None = None, cited_titles: dict | None = None) -> dict:
    """The records of one parser output (see the module notes). ``refs``: the paper's ``refs/``
    shard line (``cite_context`` needs it); ``cited_titles``: ``{paper_id: title}`` for the headers
    of ``cite_context`` records (missing → empty header)."""
    rich = rich or RichConfig.off()
    chunking = chunking or ChunkConfig()
    schema = doc.get("schema")
    if schema not in SCHEMAS:
        raise ValueError(f"unsupported schema {schema!r}; expected one of {sorted(SCHEMAS)}")
    source = doc.get("source") or {}
    sha = source.get("sha256") or ""
    if len(sha) < 16:
        raise ValueError("source.sha256 missing")
    paper_id = sha[:16]
    pipeline = doc.get("pipeline") or {}
    blocks = doc.get("blocks") or []
    by_id = {b["id"]: b for b in blocks}
    flow = sorted((b for b in blocks if b.get("order") is not None and not b.get("merged_into")),
                  key=lambda b: b["order"])
    pos = {b["id"]: i for i, b in enumerate(flow)}

    title = next((b.get("text") or "" for b in flow if b.get("role") == "title"), "")
    sec_of_block = {s["block_id"]: s["id"] for s in doc.get("sections") or []}

    # Section path per flow block.
    stack: list[dict] = []
    sec_path: dict[str, list[str]] = {}
    sec_id: dict[str, str | None] = {}
    head_path: dict[str, list[str]] = {}
    for b in flow:
        if b.get("role") == "heading":
            lvl = b.get("level") or 2
            while stack and (stack[-1].get("level") or 2) >= lvl:
                stack.pop()
            stack.append(b)
            head_path[b["id"]] = [h.get("text") or "" for h in stack]
        sec_path[b["id"]] = [h.get("text") or "" for h in stack]
        sec_id[b["id"]] = sec_of_block.get(stack[-1]["id"]) if stack else None
    cur_head: dict[str, str | None] = {}
    last = None
    for b in flow:
        if b.get("role") == "heading":
            last = b["id"]
        cur_head[b["id"]] = last

    # Abstract.
    abs_blocks = [b for b in flow if b.get("role") == "abstract"]
    if not abs_blocks:
        abs_heads = {b["id"] for b in flow if b.get("role") == "heading" and _ABSTRACT_HEAD.match(b.get("text") or "")}
        abs_blocks = [b for b in flow if b.get("role") == "paragraph" and cur_head[b["id"]] in abs_heads]
    abstract = "\n\n".join((b.get("md") or "").strip() for b in abs_blocks if (b.get("md") or "").strip())
    abs_ids = {b["id"] for b in abs_blocks}

    chunks: list[dict] = []
    counters = {k: 0 for k in (*BASE_KINDS, *rich.kinds())}
    embed_parts: dict[int, str] = {}  # id(record) -> embedded text without the header (text_forms.nohdr)

    def emit(kind, key, *, section_id, section_path, pages, bbox, object_id, block_ids, header, body,
             embed_part, meta=None, chunk_id=None, owner=None, into=None):
        ordinal = counters[kind]
        counters[kind] += 1
        text_embed = index_text(header + "\n" + embed_part)
        (chunks if into is None else into).append({
            "chunk_id": chunk_id or _sha(f"{paper_id}|{kind}|{key}|{ordinal}")[:24],
            "paper_id": owner or paper_id, "kind": kind, "ordinal": ordinal,
            "section_id": section_id, "section_path": list(section_path),
            "page_start": min(pages) if pages else None, "page_end": max(pages) if pages else None,
            "bbox": list(bbox) if bbox is not None else None, "object_id": object_id,
            "block_ids": list(block_ids), "header": header, "body": body, "text_embed": text_embed,
            "text_sha256": _sha(text_embed), "n_tokens_est": est_tokens(text_embed), "meta": meta or {},
        })
        embed_parts[id((chunks if into is None else into)[-1])] = embed_part

    # paper record
    title_block = next((b for b in flow if b.get("role") == "title"), None)
    anchor = abs_blocks or ([title_block] if title_block else [])
    emit("paper", "paper", section_id=None, section_path=[],
         pages=[b["page"] for b in anchor], bbox=title_block.get("bbox") if title_block else None,
         object_id=None, block_ids=([title_block["id"]] if title_block else []) + [b["id"] for b in abs_blocks],
         header=title, body=abstract, embed_part=abstract)

    # passages: runs inside one section
    runs: list[list[tuple[str, dict]]] = []
    run: list[tuple[str, dict]] = []
    run_sec = object()
    for b in flow:
        role = b.get("role")
        if role in ("heading", "title"):
            if run:
                runs.append(run)
            run = []
            continue
        if b["id"] in abs_ids:
            continue
        if role in RUN_ROLES:
            text = (b.get("md") or "").strip()
        elif role == "equation" and (b.get("latex") or "").strip():
            text = f"$${b['latex'].strip()}$$"
        else:
            continue
        if not text:
            continue
        if run and sec_id[b["id"]] != run_sec:  # defensive: a run never spans sections
            runs.append(run)
            run = []
        run_sec = sec_id[b["id"]]
        run.append((text, b))
    if run:
        runs.append(run)
    mx, sp = chunking.max_tokens, chunking.split_tokens
    overlap_tokens = int(chunking.overlap * mx)
    own_text: dict[str, list[tuple[str, list[str]]]] = {}  # section_id -> [(passage text, block ids)]
    for r in runs:
        prev = ""
        for g in _pack(r, mx, sp):
            first = g[0][1]
            ids = list(dict.fromkeys(b["id"] for _, b in g))
            body = "\n\n".join(t for t, _ in g)
            own_text.setdefault(sec_id[first["id"]], []).append((body, ids))
            raw, meta = body, None
            tail = _tail_sentences(prev, overlap_tokens) if prev and overlap_tokens else ""
            if tail:
                body, meta = f"{tail}\n\n{body}", {"overlap_chars": len(tail)}
            prev = raw
            path = sec_path[first["id"]]
            emit("passage", first["id"], section_id=sec_id[first["id"]], section_path=path,
                 pages=[b["page"] for _, b in g], bbox=first.get("bbox"), object_id=None, block_ids=ids,
                 header=_header(title, path), body=body, embed_part=body, meta=meta)
    footnotes = [(((f.get("text") or "").strip()), f) for f in doc.get("footnotes") or []]
    for g in _pack([u for u in footnotes if u[0]], mx, sp):
        first = g[0][1]
        body = "\n\n".join(t for t, _ in g)
        emit("passage", first["id"], section_id=None, section_path=["Footnotes"],
             pages=[f["page"] for _, f in g], bbox=first.get("bbox"), object_id=None,
             block_ids=list(dict.fromkeys(f["id"] for _, f in g)),
             header=_header(title, ["Footnotes"]), body=body, embed_part=body)

    def caption_md(cid):
        b = by_id.get(cid) if cid else None
        return (b.get("md") or "").strip() if b else ""

    def where(oid):
        return sec_id.get(oid), sec_path.get(oid, [])

    # tables
    objects: list[tuple[str, dict, str]] = []  # (kind, record, caption) for the mention context
    for t in doc.get("tables") or []:
        sid, path = where(t["id"])
        cap = caption_md(t.get("caption_id"))
        md = (t.get("md") or "").strip()
        part, n_rows, trunc = _table_embed_part(md)
        body = f"{cap}\n\n{md}" if cap else md
        embed = f"{cap}\n\n{part}" if cap else part
        emit("table", t["id"], section_id=sid, section_path=path, pages=[t["page"]], bbox=t.get("bbox"),
             object_id=t["id"], block_ids=[t["id"]] + ([t["caption_id"]] if cap else []),
             header=_header(title, path, "Table"), body=body, embed_part=embed,
             meta={"n_rows_total": n_rows, "rows_truncated": trunc})
        objects.append(("table", chunks[-1], cap))

    # equations
    for e in doc.get("equations") or []:
        latex = (e.get("latex") or "").strip()
        if not latex or e["id"] not in pos:
            continue
        sid, path = where(e["id"])
        i = pos[e["id"]]
        prev = next((b for b in reversed(flow[:i]) if b.get("role") in CONTEXT_ROLES
                     and sec_id[b["id"]] == sid and b["id"] not in abs_ids), None)
        nxt = next((b for b in flow[i + 1:] if b.get("role") in CONTEXT_ROLES
                    and sec_id[b["id"]] == sid and b["id"] not in abs_ids), None)
        before = split_sentences(prev.get("md") or "")[-1] if prev and (prev.get("md") or "").strip() else ""
        after = split_sentences(nxt.get("md") or "")[0] if nxt and (nxt.get("md") or "").strip() else ""
        body = (before + f"\n$${latex}$$\n" + after).strip()
        blk = by_id.get(e["id"], {})
        meta = {"number": blk["number"]} if blk.get("number") else {}
        emit("equation", e["id"], section_id=sid, section_path=path, pages=[e["page"]], bbox=e.get("bbox"),
             object_id=e["id"], block_ids=[e["id"]] + [b["id"] for b in (prev, nxt) if b],
             header=_header(title, path, "Equation"), body=body, embed_part=body, meta=meta)

    # figures
    for f in doc.get("figures") or []:
        cap = caption_md(f.get("caption_id"))
        lines = [cap] if cap else []
        lines += [s.strip() for s in f.get("subcaptions") or [] if s and s.strip()]
        alt = (f.get("alt") or "").strip()
        if alt and alt != cap:
            lines.append(alt)
        if not lines:
            continue
        sid, path = where(f["id"])
        body = "\n".join(lines)
        emit("figure", f["id"], section_id=sid, section_path=path, pages=[f["page"]], bbox=f.get("bbox"),
             object_id=f["id"], block_ids=[f["id"]] + ([f["caption_id"]] if cap else []),
             header=_header(title, path, "Figure"), body=body, embed_part=body, meta={"image": f.get("image")})
        objects.append(("figure", chunks[-1], cap))

    # --- rich records (PKG-176): appended after the base records, which they never change -----
    if rich.mention_context:
        sents = [(b["id"], x) for b in flow if b.get("role") in RUN_ROLES and b["id"] not in abs_ids
                 for x in mention_sentences(b.get("md") or "")]
        hinted = [(bid, x, index_text(x)) for bid, x in sents if _MENTION_HINT.search(x)]
        for kind, rec, cap in objects:
            label = caption_label(cap, kind)
            if not label:
                continue
            rx = mention_regex(kind, label)
            found = [x for _, x, folded in hinted if rx.search(folded)]
            ctx = _cut_sentences([" ".join(x.split()) for x in found], rich.context_chars)
            if ctx:
                rec["context"] = ctx

    if rich.section:
        children: dict[str, list[str]] = {}
        stack2: list[dict] = []
        for b in flow:
            if b.get("role") == "heading":
                lvl = b.get("level") or 2
                while stack2 and (stack2[-1].get("level") or 2) >= lvl:
                    stack2.pop()
                if stack2:
                    children.setdefault(stack2[-1]["id"], []).append((b.get("text") or "").strip())
                stack2.append(b)
        for s in doc.get("sections") or []:
            parts = own_text.get(s["id"])
            hb = by_id.get(s.get("block_id"))
            if not parts or hb is None or hb.get("role") != "heading":
                continue
            text, used = "", []
            for body, ids in parts:
                full = False
                for x in split_sentences(body):
                    x = " ".join(x.split())
                    if not x:
                        continue
                    cand = f"{text} {x}" if text else x
                    if est_tokens(cand) > SECTION_TOKENS:
                        if not text:  # one long first sentence: whole when it fits a passage, else cut
                            text = x if est_tokens(x) <= MAX_TOKENS else x[: MAX_TOKENS * 4].rsplit(" ", 1)[0]
                            used += [i for i in ids if i not in used]
                        full = True
                        break
                    text = cand
                    used += [i for i in ids if i not in used]
                if full:
                    break
            subs = [x for x in children.get(hb["id"], []) if x]
            body = text + (f"\nSubsections: {'; '.join(subs)}" if subs else "")
            path = head_path.get(hb["id"], [])
            emit("section", s["id"], section_id=s["id"], section_path=path, pages=[hb["page"]],
                 bbox=hb.get("bbox"), object_id=None, block_ids=[hb["id"]] + used, header=_header(title, path),
                 body=body, embed_part=body, chunk_id=_sha(f"{paper_id}|section|{s['id']}|0")[:24],
                 meta={"n_passages": len(parts), "subsections": subs})

    if rich.table_row:
        for t in doc.get("tables") or []:
            sid, path = where(t["id"])
            for r, text in table_rows(t, caption_md(t.get("caption_id")), rich.row_max_per_table):
                emit("table_row", t["id"], section_id=sid, section_path=path, pages=[t["page"]], bbox=t.get("bbox"),
                     object_id=t["id"], block_ids=[t["id"]], header=_header(title, path, "Table"), body=text,
                     embed_part=text, chunk_id=_sha(f"{paper_id}|table_row|{t['id']}|{r}")[:24],
                     meta={"row": r, "table_object_id": t["id"]})

    cites: list[dict] = []
    if rich.cite_context and refs is not None:
        if refs.get("paper_id") not in (None, paper_id):
            raise ValueError(f"refs line of {refs.get('paper_id')} given for paper {paper_id}")
        ents = {e.get("ordinal"): e for e in refs.get("entries") or []}
        groups: dict[tuple[str, str], list[tuple[int, str | None]]] = {}
        for m in refs.get("mentions") or []:
            e = ents.get(m.get("ordinal"))
            if not e or e.get("status") != "in_corpus":
                continue
            cited = e.get("paper_id")
            bid, si = m.get("block_id"), m.get("sentence_index")
            if not cited or cited == paper_id or bid not in pos or isinstance(si, bool) or not isinstance(si, int):
                continue
            groups.setdefault((cited, bid), []).append((si, e.get("ref_id")))
        found = []
        for (cited, bid), ms in groups.items():
            sents = split_sentences(by_id[bid].get("md") or "")
            first_ref: dict[int, str | None] = {}
            for si, rid in ms:
                if 0 <= si < len(sents):
                    first_ref.setdefault(si, rid)
            idx = sorted(first_ref)
            chains: list[list[int]] = []
            for i in idx:
                if chains and i - chains[-1][-1] <= 2 and \
                        min(i + 1, len(sents) - 1) - max(chains[-1][0] - 1, 0) + 1 <= CITE_MAX_SENTENCES:
                    chains[-1].append(i)
                else:
                    chains.append([i])
            for ch in chains:
                a, z = max(ch[0] - 1, 0), min(ch[-1] + 1, len(sents) - 1)
                found.append((pos[bid], ch[0], cited, bid, " ".join(x.strip() for x in sents[a:z + 1]),
                              first_ref[ch[0]], [a, z], len(ch)))
        titles = cited_titles or {}
        for _, si, cited, bid, body, rid, span, n in sorted(found, key=lambda x: (x[0], x[1], x[2])):
            emit("cite_context", bid, section_id=None, section_path=[], pages=[], bbox=None, object_id=None,
                 block_ids=[], header=titles.get(cited) or "", body=body, embed_part=body, owner=cited, into=cites,
                 chunk_id=_sha(f"{cited}|cite_context|{paper_id}|{bid}|{si}")[:24],
                 meta={"citing_paper_id": paper_id, "citing_section_path": list(sec_path.get(bid, [])),
                       "citing_block_id": bid, "ref_id": rid, "sentences": span, "n_mentions": n})

    if rich.text_forms:
        for c in [*chunks, *cites]:
            forms = {"nohdr": index_text(embed_parts[id(c)])}
            if c.get("context"):
                forms["hdr_ctx"] = c["text_embed"] + "\nMentioned: " + index_text(c["context"])
            c["text_forms"] = forms

    sections = []
    for s in doc.get("sections") or []:
        sections.append({**s, "path": head_path.get(s["block_id"], [])})
    references = [{"ref_id": r.get("id"), "ordinal": i, "text": r.get("text") or "", "page": r.get("page"),
                   "block_id": r.get("block_id")} for i, r in enumerate(doc.get("references") or [])]
    stats = {k: v for k, v in counters.items()}
    stats["reference"] = len(references)
    pages = doc.get("pages")
    n_pages = source.get("page_count") or (len(pages) if isinstance(pages, list) else pages)
    paper = {"paper_id": paper_id, "source_sha256": sha, "title": title, "abstract": abstract,
             "n_pages": n_pages, "pipeline": pipeline, "schema": schema,
             "parser_name": pipeline.get("name"), "parser_version": pipeline.get("version"),
             "recogniser": (pipeline.get("recognition") or {}).get("model_id")}
    out = {"paper": paper, "sections": sections, "chunks": chunks, "references": references, "stats": stats}
    if rich.cite_context:
        out["cite_contexts"] = cites
    return out
