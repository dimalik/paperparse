"""Benchmark data contracts: gold.json (DESIGN §16.3), test records (§16.4) and
overrides.yaml (§16.5).

Typing rule for §16.3: fields the design marks ``|None`` are nullable; all other
fields are required and non-null.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "GoldAuthor", "GoldElement", "GoldCell", "GoldTable", "GoldFigure", "GoldFootnote",
    "GoldEquation", "GoldReference", "GoldCitation", "GoldDoc",
    "TEST_PARAMS", "TEST_TYPES", "PARAM_KINDS", "canonical_json", "BenchTest", "load_tests",
    "dump_tests", "Overrides", "apply_overrides",
]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- gold.json

class GoldAuthor(_Model):
    name: str
    emails: list[str]


class GoldElement(_Model):
    id: str
    kind: Literal["heading", "paragraph", "list_item", "abstract", "caption"]
    section_path: list[str]  # titles from root; a heading includes its own title last
    level: int | None
    number: str | None
    text: str  # math -> U+FFFC, cites -> U+FFFB + cite text + U+FFFB, footnote marks removed
    fragments: list[str]
    in_appendix: bool


class GoldCell(_Model):
    r: int
    c: int
    rs: int
    cs: int
    text: str
    has_math: bool
    is_header: bool


class GoldTable(_Model):
    id: str
    label: str  # "Table 2"
    caption: str
    n_rows: int
    n_cols: int
    header_rows: int
    cells: list[GoldCell]
    in_appendix: bool
    nested: bool


class GoldFigure(_Model):
    id: str
    label: str
    caption: str
    in_appendix: bool


class GoldFootnote(_Model):
    model_config = ConfigDict(extra="forbid", populate_by_name=True,
                              serialize_by_alias=True)

    id: str
    mark: str
    text: str
    context_before: str  # <= 8 words preceding the mark, math/cite-free
    in_: Literal["body", "author", "table"] = Field(alias="in")


class GoldEquation(_Model):
    id: str
    number: str | None
    latex: str


class GoldReference(_Model):
    id: str  # "bib.bib12"
    index: int
    label: str
    raw: str
    title: str | None
    year: str | None
    first_author_surname: str | None
    fields_source: Literal["bbl", "html", "none"]


class GoldCitation(_Model):
    id: str
    context_before: str  # <= 8 words before the cite, same paragraph, math/cite-free
    ref_ids: list[str]  # gold reference ids
    element_id: str


class GoldDoc(_Model):
    paper_id: str
    arxiv_id: str
    html_source_url: str
    title: str
    authors: list[GoldAuthor]
    elements: list[GoldElement]  # document order
    tables: list[GoldTable]
    figures: list[GoldFigure]
    footnotes: list[GoldFootnote]
    equations: list[GoldEquation]
    references: list[GoldReference]
    citations: list[GoldCitation]
    urls: list[str]
    conversion_errors: int


# ---------------------------------------------------------------- test records

# type -> (required params, optional params)
TEST_PARAMS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    t: (frozenset(req), frozenset(opt))
    for t, req, opt in [
        ("text_present", ["text"], []),
        ("text_absent", ["text"], []),
        ("region_not_flow", ["page", "bbox"], []),  # page 0-based (addendum §27.3)
        ("order", ["before", "after"], []),
        ("heading", ["title"], ["level", "number", "parent_title", "depth", "number_printed"]),
        ("in_section", ["text", "section_title"], []),
        ("table_shape", ["label", "n_rows", "n_cols"], []),
        ("table_cell", ["label", "cell"],
         ["left", "right", "up", "down", "top_heading", "left_heading"]),
        ("footnote", ["marker", "text_start"], ["context_before"]),
        ("ref_count", ["n"], []),
        ("reference", ["title"], ["index", "year", "first_author_surname", "index_printed"]),
        ("citation", ["context_before", "ref_titles"], []),
        ("equation", ["number"], ["latex"]),
        ("figure", ["label", "caption_start"], []),  # no box (addendum §27.2, P11)
        ("url", ["url"], []),
        ("metadata_title", ["title"], []),
        ("metadata_authors", ["names"], []),
        ("metadata_email", ["email"], []),
    ]
}
TEST_TYPES: frozenset[str] = frozenset(TEST_PARAMS)

# type -> params left out of the test id (PKG-75: heading `depth`, gold nesting depth, was
# added beside `level`; PKG-89: heading `number_printed`, the printed label of the located
# heading line; ids, and with them flip accounting across runs, stay as before).
ID_EXCLUDED_PARAMS: dict[str, frozenset[str]] = {
    "heading": frozenset({"depth", "number_printed"}),
    # PKG-99: reference `index_printed`, the number printed in front of the entry
    "reference": frozenset({"index_printed"})}

# param name -> value kind. "str": str with a non-whitespace character; "str0": any str,
# "" included (PKG-89 `number_printed`: "" = the heading line starts with the title);
# "int0"/"int1": int >= 0 / >= 1 (bool rejected); "strlist": non-empty list of such
# strings; "bbox": 4 finite numbers with x0 <= x1 and y0 <= y1. Optional params may also be None.
PARAM_KINDS: dict[str, str] = {
    **{k: "str" for k in (
        "text", "before", "after", "title", "number", "parent_title", "section_title",
        "label", "cell", "left", "right", "up", "down", "top_heading", "left_heading",
        "marker", "text_start", "context_before", "year", "first_author_surname", "latex",
        "caption_start", "url", "email")},
    "number_printed": "str0",
    "n": "int0", "level": "int0", "index": "int0", "index_printed": "int0", "page": "int0",
    "n_rows": "int1", "n_cols": "int1", "depth": "int1",
    "ref_titles": "strlist", "names": "strlist",
    "bbox": "bbox",
}
assert all(k in PARAM_KINDS for req, opt in TEST_PARAMS.values() for k in req | opt)


def _nonblank(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _number(v: Any) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(float(v)))


def _check_value(kind: str, v: Any) -> str | None:
    """None when `v` is a valid value of `kind`, else the reason."""
    if kind == "str":
        return None if _nonblank(v) else "must be a non-blank string"
    if kind == "str0":
        return None if isinstance(v, str) else "must be a string"
    if kind in ("int0", "int1"):
        lo = 0 if kind == "int0" else 1
        ok = isinstance(v, int) and not isinstance(v, bool) and v >= lo
        return None if ok else f"must be an int >= {lo}"
    if kind == "strlist":
        ok = isinstance(v, list) and bool(v) and all(_nonblank(x) for x in v)
        return None if ok else "must be a non-empty list of non-blank strings"
    if kind == "bbox":
        ok = (isinstance(v, (list, tuple)) and len(v) == 4 and all(_number(x) for x in v)
              and v[0] <= v[2] and v[1] <= v[3])
        return None if ok else "must be 4 finite numbers with x0 <= x1 and y0 <= y1"
    raise AssertionError(kind)


def canonical_json(x: Any) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class BenchTest(_Model):
    id: str
    paper_id: str
    pdf_id: Literal["arxiv", "venue"]
    type: str
    page: int | None
    params: dict[str, Any]
    tags: list[str] = []
    source: Literal["auto", "manual"] = "auto"
    verified: bool = False
    max_diffs: int = 0

    @model_validator(mode="after")
    def _check_params(self) -> BenchTest:
        spec = TEST_PARAMS.get(self.type)
        if spec is None:
            raise ValueError(f"unknown test type {self.type!r}")
        required, optional = spec
        keys = set(self.params)
        missing = required - keys
        if missing:
            raise ValueError(f"{self.type}: missing required params {sorted(missing)}")
        unknown = keys - required - optional
        if unknown:
            raise ValueError(f"{self.type}: unknown params {sorted(unknown)}")
        for k in sorted(keys):
            v = self.params[k]
            if v is None and k in optional:
                continue
            why = _check_value(PARAM_KINDS[k], v)
            if why is not None:
                raise ValueError(f"{self.type}: param {k!r} {why} (got {v!r})")
        if self.page is not None and self.page < 0:
            raise ValueError(f"page must be None or >= 0 (got {self.page})")
        if self.max_diffs < 0:
            raise ValueError(f"max_diffs must be >= 0 (got {self.max_diffs})")
        return self

    @staticmethod
    def make_id(paper_id: str, pdf_id: str, type: str, params: dict[str, Any]) -> str:
        """Stable id from (paper, pdf, type, params); params of `ID_EXCLUDED_PARAMS` (added
        by a measurement change after the tests existed) are not part of the id material."""
        skip = ID_EXCLUDED_PARAMS.get(type, frozenset())
        payload = canonical_json([paper_id, pdf_id, type,
                                  {k: v for k, v in params.items() if k not in skip}])
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]

    @classmethod
    def make(cls, type: str, params: dict[str, Any], *, paper_id: str, pdf_id: str,
             page: int | None = None, tags: Iterable[str] = (), source: str = "auto",
             verified: bool = False, max_diffs: int = 0) -> BenchTest:
        return cls(
            id=cls.make_id(paper_id, pdf_id, type, params),
            paper_id=paper_id, pdf_id=pdf_id, type=type, page=page,  # type: ignore[arg-type]
            params=dict(params), tags=list(tags), source=source,  # type: ignore[arg-type]
            verified=verified, max_diffs=max_diffs,
        )


def _check_unique(tests: Iterable[BenchTest], where: str) -> None:
    seen: set[str] = set()
    for t in tests:
        if t.id in seen:
            raise ValueError(f"{where}: duplicate test id {t.id!r}")
        seen.add(t.id)


def load_tests(path: str | Path,
               expect: tuple[str, str] | None = None) -> list[BenchTest]:
    """Read a JSONL file of tests (blank lines ignored).

    Raises ``ValueError`` on a duplicate test id and, when ``expect=(paper_id, pdf_id)``
    is given, on a test of another paper or PDF."""
    out: list[BenchTest] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(BenchTest.model_validate_json(line))
    _check_unique(out, str(path))
    if expect is not None:
        for t in out:
            if (t.paper_id, t.pdf_id) != tuple(expect):
                raise ValueError(f"{path}: test {t.id} belongs to {t.paper_id}/{t.pdf_id}, "
                                 f"expected {expect[0]}/{expect[1]}")
    return out


def _sort_key(t: BenchTest) -> tuple[str, int, str]:
    return (t.type, t.page if t.page is not None else -1, t.id)


def dump_tests(tests: Iterable[BenchTest], path: str | Path) -> None:
    """Write tests as JSONL, one per line, sorted by (type, page or -1, id)."""
    lines = [json.dumps(t.model_dump(mode="json"), ensure_ascii=False)
             for t in sorted(tests, key=_sort_key)]
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


# ---------------------------------------------------------------- overrides.yaml

class Overrides(_Model):
    drop: list[str] = []
    edit: dict[str, dict[str, Any]] = {}  # test id -> params to overwrite
    add: list[BenchTest] = []
    verify: list[str] = []

    @classmethod
    def load(cls, path: str | Path) -> Overrides:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls.model_validate(data or {})


def apply_overrides(tests: list[BenchTest], overrides: Overrides, *, paper_id: str,
                    pdf_id: str) -> tuple[list[BenchTest], list[str]]:
    """Apply the overrides of paper `paper_id` to the tests of PDF `pdf_id`, in order:
    drop, edit, verify, add.

    Returns ``(tests, unknown_ids)`` where unknown_ids lists (once, in first-seen
    order) the ids named in drop/edit/verify that are not in the input tests (ids of
    the other PDF's tests are expected here). The input list and its tests are not
    mutated; edited tests keep their id and are re-validated against the params table.

    An ``add`` entry is appended only when its ``paper_id``/``pdf_id`` equal the
    arguments; entries for the other PDF of the paper are skipped. Raises
    ``ValueError`` for an ``add`` entry of another paper and when the resulting test
    ids are not unique.
    """
    for t in overrides.add:
        if t.paper_id != paper_id:
            raise ValueError(f"overrides of {paper_id}: add entry {t.id} belongs to paper "
                             f"{t.paper_id!r}")

    known = {t.id for t in tests}
    unknown: list[str] = []
    for tid in [*overrides.drop, *overrides.edit, *overrides.verify]:
        if tid not in known and tid not in unknown:
            unknown.append(tid)

    # 1. drop
    drop = set(overrides.drop)
    out = [t for t in tests if t.id not in drop]

    # 2. edit (id is kept)
    for i, t in enumerate(out):
        patch = overrides.edit.get(t.id)
        if patch is not None:
            data = t.model_dump(mode="json")
            data["params"] = {**data["params"], **patch}
            out[i] = BenchTest.model_validate(data)

    # 3. verify
    verify = set(overrides.verify)
    out = [t.model_copy(update={"verified": True}) if t.id in verify else t for t in out]

    # 4. add (this PDF only, forced manual)
    out.extend(t.model_copy(update={"source": "manual"}, deep=True)
               for t in overrides.add if t.pdf_id == pdf_id)
    _check_unique(out, f"overrides of {paper_id}/{pdf_id}")
    return out, unknown
