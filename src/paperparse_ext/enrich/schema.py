"""Record format ``paperparse-enrich/1``: validation and normalisers. Standard library only.

``validate(record)`` returns a list of errors, each prefixed with a JSON path; empty = valid.
Keys a model or person writes (input keys) and keys ``put`` computes (computed keys) are both
accepted; anything else is an error. Computed keys in the input are overwritten by ``put``.
"""

from __future__ import annotations

import re
import unicodedata

__all__ = ["SCHEMA", "PAPER_TYPES", "META_LISTS", "norm_term", "lang_norm", "slug", "profile_id", "validate"]

SCHEMA = "paperparse-enrich/1"
PAPER_TYPES = ("system", "resource", "shared_task_overview", "survey", "analysis", "other")
# meta lists of {name, evidence} items (languages also carry ``code``)
META_LISTS = ("tasks", "datasets", "methods", "metrics", "model_families", "contributions", "limitations",
              "languages")
SUMMARY_PARTS = ("tldr", "problem")
FACT_OPTIONAL = ("task", "dataset", "language", "unit", "split", "system", "setting", "is_own")

_TOP_INPUT = {"schema", "paper_id", "profile", "created", "usage", "summary", "keywords", "meta", "facts"}
_TOP_COMPUTED = {"profile_id", "bundle_sha256", "stats"}
_PROFILE_KEYS = {"prompt", "prompt_sha256", "model", "params"}
_USAGE_KEYS = {"tokens_in", "tokens_out", "cost_usd", "seconds"}
_META_KEYS = set(META_LISTS) | {"paper_type", "code_urls"}
_ITEM_KEYS = {"name", "evidence"}
_ITEM_COMPUTED = {"grounded", "norm"}
_PART_KEYS = {"text", "evidence"}
_EV_KEYS = {"id", "quote"}
_EV_COMPUTED = {"found"}
_KW_KEYS = {"term"}
_KW_COMPUTED = {"norm", "in_text"}
_FACT_KEYS = {"metric", "value", "locator", "quote", *FACT_OPTIONAL}
_FACT_COMPUTED = {"id", "page", "value_num", "norms", "checks", "grounded"}
_LOC_TABLE = {"object_id", "row", "col", "row_header", "col_header"}
_LOC_BLOCK = {"block_id"}

_PAPER_ID = re.compile(r"^[0-9a-f]{16}$")
_EV_ID = re.compile(r"^[bt]:\S+$")
_CODE = re.compile(r"^[a-z]{2,3}$")
_SLUG = re.compile(r"[^a-z0-9.]+")


def norm_term(s) -> str:
    """NFKC, lower case, every non letter/digit character to a space, collapsed, stripped."""
    if s is None:
        return ""
    s = unicodedata.normalize("NFKC", str(s)).lower()
    return " ".join("".join(ch if ch.isalnum() else " " for ch in s).split())


def lang_norm(name=None, code=None) -> str:
    """A 2–3 lower-case ASCII letter code wins; else ``norm_term(name)``. For a fact pass the
    ``language`` string as ``name`` (a 2–3 letter lower-case string counts as a code)."""
    for v in (code, name):
        if isinstance(v, str) and _CODE.match(v):
            return v
    return norm_term(name)


def slug(s) -> str:
    return _SLUG.sub("-", str(s or "").lower())


def profile_id(profile: dict) -> str:
    return slug(profile.get("prompt")) + "__" + slug(profile.get("model"))


def _is_str(v) -> bool:
    return isinstance(v, str)


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _unknown(d: dict, allowed: set, path: str, errs: list) -> None:
    for k in sorted(set(d) - allowed):
        errs.append(f"{path}.{k}: unknown key" if path else f"{k}: unknown key")


def _evidence(ev, path: str, errs: list) -> None:
    if not isinstance(ev, list):
        errs.append(f"{path}: must be a list")
        return
    for i, e in enumerate(ev):
        p = f"{path}[{i}]"
        if not isinstance(e, dict):
            errs.append(f"{p}: must be an object")
            continue
        _unknown(e, _EV_KEYS | _EV_COMPUTED, p, errs)
        if not _is_str(e.get("id")) or not _EV_ID.match(e["id"]):
            errs.append(f"{p}.id: needs 'b:<block id>' or 't:<table id>'")
        if not _is_str(e.get("quote")):
            errs.append(f"{p}.quote: required string")


def _meta(meta, errs: list) -> None:
    if not isinstance(meta, dict):
        errs.append("meta: required object")
        return
    _unknown(meta, _META_KEYS, "meta", errs)
    for key in META_LISTS:
        items = meta.get(key, [])
        if items is None:
            items = []
        if not isinstance(items, list):
            errs.append(f"meta.{key}: must be a list")
            continue
        allowed = _ITEM_KEYS | _ITEM_COMPUTED | ({"code"} if key == "languages" else set())
        for i, it in enumerate(items):
            p = f"meta.{key}[{i}]"
            if not isinstance(it, dict):
                errs.append(f"{p}: must be an object")
                continue
            _unknown(it, allowed, p, errs)
            if not _is_str(it.get("name")) or not it["name"].strip():
                errs.append(f"{p}.name: required non-empty string")
            if key == "languages" and it.get("code") is not None and not _is_str(it.get("code")):
                errs.append(f"{p}.code: must be a string or null")
            _evidence(it.get("evidence", []), f"{p}.evidence", errs)
    pt = meta.get("paper_type")
    if pt is not None and pt not in PAPER_TYPES:
        errs.append(f"meta.paper_type: {pt!r} not one of {', '.join(PAPER_TYPES)}")
    urls = meta.get("code_urls", [])
    if urls is not None and (not isinstance(urls, list) or not all(_is_str(u) for u in urls)):
        errs.append("meta.code_urls: must be a list of strings")


def _locator(loc, path: str, errs: list) -> None:
    if not isinstance(loc, dict):
        errs.append(f"{path}: required object")
        return
    table = all(k in loc for k in ("object_id", "row", "col"))
    block = "block_id" in loc
    if table == block or (block and set(loc) & _LOC_TABLE) or (table and set(loc) & _LOC_BLOCK):
        errs.append(f"{path}: needs object_id+row+col or block_id")
        return
    if table:
        _unknown(loc, _LOC_TABLE, path, errs)
        if not _is_str(loc["object_id"]) or not loc["object_id"]:
            errs.append(f"{path}.object_id: required non-empty string")
        for k in ("row", "col"):
            if not _is_int(loc[k]) or loc[k] < 0:
                errs.append(f"{path}.{k}: must be an integer >= 0")
        for k in ("row_header", "col_header"):
            if loc.get(k) is not None and not _is_str(loc[k]):
                errs.append(f"{path}.{k}: must be a string or null")
    else:
        _unknown(loc, _LOC_BLOCK, path, errs)
        if not _is_str(loc["block_id"]) or not loc["block_id"]:
            errs.append(f"{path}.block_id: required non-empty string")


def _facts(facts, errs: list) -> None:
    if not isinstance(facts, list):
        errs.append("facts: required list")
        return
    for i, f in enumerate(facts):
        p = f"facts[{i}]"
        if not isinstance(f, dict):
            errs.append(f"{p}: must be an object")
            continue
        _unknown(f, _FACT_KEYS | _FACT_COMPUTED, p, errs)
        if not _is_str(f.get("metric")) or not f["metric"].strip():
            errs.append(f"{p}.metric: required non-empty string")
        v = f.get("value")
        if not ((_is_str(v) and v.strip()) or _is_num(v)):
            errs.append(f"{p}.value: required string (or number)")
        if not _is_str(f.get("quote")):
            errs.append(f"{p}.quote: required string")
        if "locator" not in f:
            errs.append(f"{p}.locator: required")
        else:
            _locator(f["locator"], f"{p}.locator", errs)
        for k in FACT_OPTIONAL:
            v = f.get(k)
            if v is None:
                continue
            if k == "is_own":
                if not isinstance(v, bool):
                    errs.append(f"{p}.is_own: must be true, false or null")
            elif not _is_str(v):
                errs.append(f"{p}.{k}: must be a string or null")


def validate(record) -> list[str]:
    errs: list[str] = []
    if not isinstance(record, dict):
        return ["$: record must be a JSON object"]
    _unknown(record, _TOP_INPUT | _TOP_COMPUTED, "", errs)
    if record.get("schema") != SCHEMA:
        errs.append(f"schema: must be {SCHEMA!r}")
    if not _is_str(record.get("paper_id")) or not _PAPER_ID.match(record["paper_id"]):
        errs.append("paper_id: required, 16 lower-case hex characters")
    prof = record.get("profile")
    if not isinstance(prof, dict):
        errs.append("profile: required object")
    else:
        _unknown(prof, _PROFILE_KEYS, "profile", errs)
        for k in ("prompt", "model"):
            if not _is_str(prof.get(k)) or not prof[k].strip():
                errs.append(f"profile.{k}: required non-empty string")
        if prof.get("prompt_sha256") is not None and not _is_str(prof["prompt_sha256"]):
            errs.append("profile.prompt_sha256: must be a string or null")
        if prof.get("params") is not None and not isinstance(prof["params"], dict):
            errs.append("profile.params: must be an object or null")
    if record.get("created") is not None and not _is_str(record["created"]):
        errs.append("created: must be a string or null")
    usage = record.get("usage")
    if usage is not None:
        if not isinstance(usage, dict):
            errs.append("usage: must be an object or null")
        else:
            _unknown(usage, _USAGE_KEYS, "usage", errs)
            for k in _USAGE_KEYS & set(usage):
                if usage[k] is not None and not _is_num(usage[k]):
                    errs.append(f"usage.{k}: must be a number or null")
    summ = record.get("summary")
    if summ is not None:
        if not isinstance(summ, dict):
            errs.append("summary: must be an object or null")
        else:
            _unknown(summ, set(SUMMARY_PARTS), "summary", errs)
            for part in SUMMARY_PARTS:
                v = summ.get(part)
                if v is None:
                    continue
                p = f"summary.{part}"
                if not isinstance(v, dict):
                    errs.append(f"{p}: must be an object or null")
                    continue
                _unknown(v, _PART_KEYS | _ITEM_COMPUTED, p, errs)
                if not _is_str(v.get("text")):
                    errs.append(f"{p}.text: required string")
                _evidence(v.get("evidence", []), f"{p}.evidence", errs)
    if "keywords" not in record:
        errs.append("keywords: required list")
    elif not isinstance(record["keywords"], list):
        errs.append("keywords: must be a list")
    else:
        for i, kw in enumerate(record["keywords"]):
            p = f"keywords[{i}]"
            if not isinstance(kw, dict):
                errs.append(f"{p}: must be an object")
                continue
            _unknown(kw, _KW_KEYS | _KW_COMPUTED, p, errs)
            if not _is_str(kw.get("term")) or not kw["term"].strip():
                errs.append(f"{p}.term: required non-empty string")
    if "meta" not in record:
        errs.append("meta: required object")
    else:
        _meta(record["meta"], errs)
    if "facts" not in record:
        errs.append("facts: required list")
    else:
        _facts(record["facts"], errs)
    return errs
