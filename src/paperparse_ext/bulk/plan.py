"""Scope rules (``paperparse-bulk-scope/1``), dedup and estimates.

An item gets the enabled matching rule with the highest priority (ties: the first in the file);
its priority is the rule's unless ``add-ids --priority`` set an override for it. Dedup among items
that got a rule: items sharing a non-empty DOI (case-insensitive) or arXiv id form a group; the
survivor is an item that already has a file (fetched / added / parse_failed) if any, else the one
with the higher priority, then ``acl`` before ``arxiv``, then the smaller ``item_id``; the others
become ``skipped`` with ``dup_of:<survivor>``. Only items in ``known`` / ``planned`` are changed.

Estimates per rule are over the items that are (or would be) kept, i.e. not ``skipped`` /
``failed``: ``est_pages = sum(n_pages known) + n_without × pages_per_paper_est``,
``est_gb = items × mb_per_paper_est / 1024``, ``est_parse_days_24h = est_pages / ppm / 1440``.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

__all__ = ["SCOPE_SCHEMA", "DEFAULT_SCOPE", "ScopeError", "load_scope", "assign", "compute_plan"]

SCOPE_SCHEMA = "paperparse-bulk-scope/1"
DEFAULT_SCOPE = Path(__file__).parent / "scopes" / "default.json"
WHERE_KEYS = {"source", "set", "year_from", "year_to", "venues", "volumes", "match"}
HAS_FILE = ("fetched", "added", "parse_failed")
CHANGEABLE = ("known", "planned")
DROPPED = ("skipped", "failed")


class ScopeError(Exception):
    pass


def load_scope(path: Path | None = None) -> dict:
    path = Path(path) if path else DEFAULT_SCOPE
    try:
        with open(path, encoding="utf-8") as f:
            scope = json.load(f)
    except ValueError as e:
        raise ScopeError(f"{path}: not JSON: {e}") from e
    if scope.get("schema", SCOPE_SCHEMA) != SCOPE_SCHEMA:
        raise ScopeError(f"{path}: schema {scope.get('schema')!r}, expected {SCOPE_SCHEMA!r}")
    rules = scope.get("rules")
    if not isinstance(rules, list) or not rules:
        raise ScopeError(f"{path}: no rules")
    seen = set()
    for r in rules:
        name = r.get("name")
        if not name or name in seen:
            raise ScopeError(f"{path}: missing or duplicate rule name {name!r}")
        seen.add(name)
        if not isinstance(r.get("priority"), int):
            raise ScopeError(f"{path}: rule {name}: priority must be an integer")
        where = r.get("where") or {}
        bad = set(where) - WHERE_KEYS
        if bad:
            raise ScopeError(f"{path}: rule {name}: unknown where keys {sorted(bad)}")
        if "match" in where:
            try:
                r["_re"] = re.compile(where["match"], re.I)
            except re.error as e:
                raise ScopeError(f"{path}: rule {name}: bad regular expression: {e}") from e
    scope.setdefault("pages_per_paper_est", 12)
    scope.setdefault("mb_per_paper_est", 4)
    return scope


def _matches(rule: dict, it: dict) -> bool:
    w = rule.get("where") or {}
    if "source" in w and it.get("source") != w["source"]:
        return False
    if "set" in w and it.get("set_name") != w["set"]:
        return False
    y = it.get("year")
    if "year_from" in w and (y is None or y < w["year_from"]):
        return False
    if "year_to" in w and (y is None or y > w["year_to"]):
        return False
    if "venues" in w and it.get("venue") not in w["venues"]:
        return False
    if "volumes" in w and it.get("volume") not in w["volumes"]:
        return False
    if "match" in w:
        rx = rule.get("_re") or re.compile(w["match"], re.I)
        if not rx.search(f"{it.get('title') or ''}\n{it.get('abstract') or ''}"):
            return False
    return True


def assign(items: list[dict], scope: dict) -> dict[str, dict]:
    """``{item_id: rule}`` for items with an enabled matching rule."""
    order = sorted((r for r in scope["rules"] if r.get("enabled", True)), key=lambda r: -r["priority"])
    out = {}
    for it in items:
        for r in order:  # sorted() is stable: ties keep file order
            if _matches(r, it):
                out[it["item_id"]] = r
                break
    return out


def _dedup(ruled: list[dict], prio: dict[str, int]) -> dict[str, str]:
    """``{loser_item_id: survivor_item_id}``."""
    parent: dict[str, str] = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_key: dict[str, str] = {}
    for it in ruled:
        find(it["item_id"])
        for key in (f"doi:{(it.get('doi') or '').strip().lower()}" if (it.get("doi") or "").strip() else None,
                    f"arxiv:{(it.get('arxiv_id') or '').strip().lower()}" if (it.get("arxiv_id") or "").strip()
                    else None):
            if key is None:
                continue
            if key in by_key:
                parent[find(it["item_id"])] = find(by_key[key])
            else:
                by_key[key] = it["item_id"]
    groups: dict[str, list[dict]] = defaultdict(list)
    for it in ruled:
        groups[find(it["item_id"])].append(it)
    losers = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        win = min(members, key=lambda m: (m["state"] not in HAS_FILE, -prio[m["item_id"]],
                                          m.get("source") != "acl", m["item_id"]))
        for m in members:
            if m is not win:
                losers[m["item_id"]] = win["item_id"]
    return losers


def compute_plan(items: list[dict], scope: dict, ppm: float = 16.0) -> dict:
    """Pure: returns ``{"report": …, "changes": [(item_id, state, rule, priority, detail)]}``."""
    rules = assign(items, scope)
    prio = {}
    for iid, r in rules.items():
        prio[iid] = r["priority"]
    by_id = {it["item_id"]: it for it in items}
    for iid in rules:
        ov = by_id[iid].get("priority_override")
        if ov is not None:
            prio[iid] = ov
    ruled = [by_id[i] for i in rules]
    losers = _dedup(ruled, prio)

    changes = []
    projected: dict[str, str] = {}
    for it in items:
        iid, st = it["item_id"], it["state"]
        if st not in CHANGEABLE:
            projected[iid] = st
            continue
        r = rules.get(iid)
        if r is None:
            projected[iid] = "known"
            if st == "planned":
                changes.append((iid, "known", None, None, None))
        elif iid in losers:
            projected[iid] = "skipped"
            changes.append((iid, "skipped", r["name"], prio[iid], f"dup_of:{losers[iid]}"))
        else:
            projected[iid] = "planned"
            if (st, it.get("rule"), it.get("priority"), it.get("detail")) != ("planned", r["name"], prio[iid], None):
                changes.append((iid, "planned", r["name"], prio[iid], None))

    ppp, mbpp = scope["pages_per_paper_est"], scope["mb_per_paper_est"]

    def est(members: list[dict]) -> dict:
        kept = [m for m in members if projected[m["item_id"]] not in DROPPED]
        pages = sum(m["n_pages"] for m in kept if m.get("n_pages")) + \
            sum(1 for m in kept if not m.get("n_pages")) * ppp
        return {"items": len(members), "kept": len(kept),
                "by_state": dict(sorted(Counter(projected[m["item_id"]] for m in members).items())),
                "est_pages": pages, "est_gb": round(len(kept) * mbpp / 1024, 3),
                "est_parse_days_24h": round(pages / ppm / 1440, 3)}

    per_rule: dict[str, list[dict]] = {r["name"]: [] for r in scope["rules"]}
    for iid, r in rules.items():
        per_rule[r["name"]].append(by_id[iid])
    report = {
        "rules": {r["name"]: {"priority": r["priority"], "enabled": r.get("enabled", True),
                              **est(per_rule[r["name"]])} for r in scope["rules"]},
        "total": est(ruled),
        "unassigned": len(items) - len(ruled),
        "items": len(items),
        "dups": len(losers),
        "changes": dict(sorted(Counter(c[1] if c[1] != "known" else "to_known" for c in changes).items())),
        "ppm": ppm,
    }
    return {"report": report, "changes": changes}
