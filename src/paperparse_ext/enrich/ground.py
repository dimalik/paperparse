"""Deterministic verification of a record against the stored bundle (design part 2, §15.2).

Exact, not fuzzy: a quote is found when its folded form is a substring of the folded source text.
Whatever a record claims under computed names (``found``, ``grounded``, ``checks`` …) is replaced.
"""

from __future__ import annotations

import copy
import re
import unicodedata
from decimal import Decimal, InvalidOperation

from .render import flow_text
from .schema import META_LISTS, SUMMARY_PARTS, lang_norm, norm_term, profile_id
from .tables import grid, header_components, header_rows, number, numbers

__all__ = ["fold", "strip_emphasis", "Source", "ground"]

_FOLD_DASH = str.maketrans({"−": "-", "–": "-", "—": "-", "‐": "-", "‑": "-",
                            "­": None})
_WS = re.compile(r"\s+")
# Markdown emphasis: ** and __ anywhere; a single * or _ only at a word edge (``*x*``, ``_x_``), so
# ``F_1``, ``snake_case`` and a spaced ``a * b`` are kept.
_EMPH = re.compile(r"\*\*|__|(?<![\w*])[*_](?=[^\s*_])|(?<=[^\s*_])[*_](?![\w*])")
FACT_TEXT_FIELDS = ("dataset", "metric", "system", "task", "language")


def fold(s) -> str:
    s = unicodedata.normalize("NFKC", str(s or "")).translate(_FOLD_DASH)
    return _WS.sub(" ", s).strip()


def strip_emphasis(s) -> str:
    return _EMPH.sub("", str(s or ""))


def _cmp(s) -> str:
    """Comparison form for grounding: emphasis markers stripped, then ``fold``. Stored text is not changed."""
    return fold(strip_emphasis(s))


def _dec(v: str | None):
    if v is None:
        return None
    try:
        return Decimal(v)
    except InvalidOperation:
        return None


class Source:
    """Lookups over one bundle document (``paper.json``)."""

    def __init__(self, doc: dict):
        self.doc = doc
        self.blocks = {b["id"]: b for b in doc.get("blocks") or []}
        self.tables = {t["id"]: t for t in doc.get("tables") or []}
        self._grids: dict = {}
        self._heads: dict = {}
        self._folded: dict = {}
        self.flow_norm = norm_term(flow_text(doc))

    def grid(self, table_id: str) -> list[list[str]] | None:
        t = self.tables.get(table_id)
        if t is None:
            return None
        if table_id not in self._grids:
            self._grids[table_id] = grid(t)
        return self._grids[table_id]

    def components(self, table_id: str) -> dict:
        """The table's column header components (``tables.header_components`` over its structural header
        rows, ``tables.header_rows``), computed once per table."""
        if table_id not in self._heads:
            t = self.tables.get(table_id)
            g = self.grid(table_id) or []
            self._heads[table_id] = header_components(g, header_rows(t) if t is not None else 1)
        return self._heads[table_id]

    def _sources(self, ev_id: str) -> list[str]:
        if ev_id in self._folded:
            return self._folded[ev_id]
        kind, _, oid = (ev_id or "").partition(":")
        out: list[str] = []
        if kind == "b" and oid in self.blocks:
            out = [_cmp(self.blocks[oid].get("md") or "")]
        elif kind == "t" and oid in self.tables:
            cap = self.blocks.get(self.tables[oid].get("caption_id") or "")
            cap_md = (cap.get("md") or "") if cap else ""
            # the stored grid, and the grid with header colspans filled in (what render shows)
            for g in (grid(self.tables[oid], raw=True), self.grid(oid)):
                cells = " ".join(c for row in g for c in row)
                v = _cmp((cap_md + " " + cells).replace("|", ""))
                if v not in out:
                    out.append(v)
        self._folded[ev_id] = out
        return out

    def found(self, ev_id: str, quote) -> bool:
        srcs = self._sources(ev_id)
        if not srcs or not isinstance(quote, str):
            return False
        q = quote.replace("|", "") if ev_id.startswith("t:") else quote
        q = _cmp(q)
        return len(q) >= 3 and any(q in s for s in srcs)

    def page(self, oid: str | None, table: bool) -> int | None:
        obj = (self.tables if table else self.blocks).get(oid or "")
        if obj is None or obj.get("page") is None:
            return None
        return obj["page"] + 1


def _evidence(src: Source, ev) -> bool:
    any_found = False
    for e in ev or []:
        e["found"] = src.found(e.get("id") or "", e.get("quote"))
        any_found = any_found or e["found"]
    return any_found


def _headers_found(g: list[list[str]], row: int, col: int, rh, ch, comps_all: dict | None = None) -> tuple[bool, str | None]:
    """``(ok, col_match)``. Row header: its norm is a substring of a cell of the row. Column header:
    its norm equals the norm of the full path above the cell ("Dev / P") or of one component;
    ``col_match`` is ``"path"`` or ``"component"`` (None when no column header is stated)."""
    if rh:
        n = norm_term(rh)
        if not any(n in norm_term(c) for c in g[row]):
            return False, None
    if not ch:
        return True, None
    n = norm_term(ch)
    if comps_all is None:
        comps_all = header_components(g)
    comps = [x for i, x in comps_all.get(col, ()) if i < row]
    if n and n == norm_term(" / ".join(comps)):
        return True, "path"
    if n and any(n == norm_term(c) for c in comps):
        return True, "component"
    return False, None


def _fact(src: Source, f: dict, i: int) -> None:
    f["id"] = f"f{i + 1:03d}"
    loc = f.get("locator") or {}
    is_table = "object_id" in loc
    value = f.get("value")
    vnum = number(str(value)) if value is not None else None
    vdec = _dec(vnum)
    quote = f.get("quote")
    checks: dict = {}
    if is_table:
        checks["quote_found"] = src.found(f"t:{loc['object_id']}", quote)
    else:
        checks["quote_found"] = src.found(f"b:{loc.get('block_id')}", quote)
    checks["value_in_quote"] = vdec is not None and any(_dec(n) == vdec for n in numbers(quote or ""))
    if is_table:
        g = src.grid(loc["object_id"]) or []
        r, c = loc.get("row"), loc.get("col")
        inside = isinstance(r, int) and isinstance(c, int) and 0 <= r < len(g) and 0 <= c < len(g[r])
        cell = number(g[r][c]) if inside else None
        checks["cell_match"] = bool(inside and cell is not None and vdec is not None and _dec(cell) == vdec)
        ok, how = _headers_found(g, r, c, loc.get("row_header"), loc.get("col_header"),
                                 src.components(loc["object_id"])) if inside else (False, None)
        checks["headers_found"] = ok
        checks["col_header_match"] = how
    else:
        checks["cell_match"] = None
        checks["headers_found"] = None
        checks["col_header_match"] = None
    checks["fields_in_text"] = {
        k: (None if not f.get(k) else (bool(norm_term(f[k])) and norm_term(f[k]) in src.flow_norm))
        for k in FACT_TEXT_FIELDS}
    grounded = checks["quote_found"] and checks["value_in_quote"]
    if is_table:
        grounded = grounded and checks["cell_match"] and checks["headers_found"]
    f["checks"] = checks
    f["grounded"] = bool(grounded)
    f["page"] = src.page(loc.get("object_id") if is_table else loc.get("block_id"), is_table)
    f["value_num"] = float(vnum) if vdec is not None else None
    f["norms"] = {"task": norm_term(f.get("task")), "dataset": norm_term(f.get("dataset")),
                  "metric": norm_term(f.get("metric")), "language": lang_norm(f.get("language"))}


def ground(record: dict, doc: dict, bundle_sha256: str | None = None) -> dict:
    """A copy of a valid record with every computed field filled in."""
    rec = copy.deepcopy(record)
    src = Source(doc)
    rec["profile_id"] = profile_id(rec["profile"])
    rec["bundle_sha256"] = bundle_sha256
    summ = rec.get("summary")
    if isinstance(summ, dict):
        for part in SUMMARY_PARTS:
            p = summ.get(part)
            if isinstance(p, dict):
                p.setdefault("evidence", [])
                p["grounded"] = _evidence(src, p["evidence"])
                p["norm"] = norm_term(p.get("text"))
    meta = rec["meta"]
    n_items = n_meta_ok = 0
    for key in META_LISTS:
        items = meta.get(key) or []
        for it in items:
            it.setdefault("evidence", [])
            it["grounded"] = _evidence(src, it["evidence"])
            it["norm"] = lang_norm(it.get("name"), it.get("code")) if key == "languages" else norm_term(it["name"])
            n_items += 1
            n_meta_ok += it["grounded"]
    for kw in rec["keywords"]:
        kw["norm"] = norm_term(kw["term"])
        kw["in_text"] = bool(kw["norm"]) and kw["norm"] in src.flow_norm
    for i, f in enumerate(rec["facts"]):
        _fact(src, f, i)
    rec["stats"] = {"facts": len(rec["facts"]), "facts_grounded": sum(f["grounded"] for f in rec["facts"]),
                    "meta_items": n_items, "meta_grounded": n_meta_ok, "keywords": len(rec["keywords"]),
                    "keywords_in_text": sum(k["in_text"] for k in rec["keywords"])}
    return rec
