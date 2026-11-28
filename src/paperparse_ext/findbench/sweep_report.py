"""Sweep reports (design part 2 §15.4; PKG-20261127-186).

``build(cfg, state)`` → the report object (``reports/sweeps-detail.json``); ``render_md`` → ``reports/sweeps.md``:
the sweep file's sha256 first, then the counts line (split, adopted / confirmed / rejected …) and the note on
expected false adoptions, then the **summary table of held-out numbers only**, then one section per sweep: the
grid, the selection-split table (every row of it carries ``TUNING_LABEL``; the label appears nowhere else),
the selected arm and why (gain, tie-break step), the held-out line and the outcome. ``tunables_md`` is the
first table of ``reports/bench.md`` (default, adopted value, held-out gain with interval, outcome).
``emit_config`` fills a full-run config template from the adopted state. PKG-188: an "Unsupported profiles" section
(profile, reason, source, the sweeps and arms dropped) and one line per dropped arm; ``emit_config`` carries the
index-sourced marks as ``unsupported_profiles`` and the dropped arms as ``sweeps_adopted.dropped_arms`` (both omitted
when empty).
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

from . import sweep as S

__all__ = ["build", "render_md", "tunables_md", "write", "emit_config", "TUNING_LABEL", "TUNABLES_MARK"]

TUNING_LABEL = "[tuning]"
TUNABLES_MARK = ("<!-- tunables -->", "<!-- /tunables -->")
_PH = re.compile(r"^\{\{(sweep|sweeps):([^{}]+)\}\}$")


def _n(x, nd=4):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _iv(iv):
    if not iv or iv[0] is None:
        return "–"
    return f"[{iv[0]:+.4f}, {iv[1]:+.4f}]"


def _held(rec: dict) -> dict | None:
    return ((rec.get("adoption") or {}).get("held_out")) or None


def build(cfg: dict, state: dict) -> dict:
    sweeps = state.get("sweeps") or {}
    counts = {k: 0 for k in ("adopted", "confirmed", "not confirmed", "default kept", "blocked", "pending", "failed",
                             "checked")}
    rows = []
    for s in cfg["sweeps"]:
        r = sweeps.get(s["id"]) or {"status": "pending", "why": "not run"}
        st = r.get("status", "pending")
        counts[st] = counts.get(st, 0) + 1
        conf = (r.get("adoption") or {}).get("confirmation")
        if st == "adopted" and conf == "confirmed":
            counts["confirmed"] += 1
        h = _held(r) or {}
        rows.append({"id": s["id"], "title": s["title"], "status": st, "why": r.get("why"),
                     "adopted": r.get("adopted_values") if st == "adopted" else None,
                     "confirmation": conf, "judged": r.get("judged"),
                     "held_out": {"metric": h.get("metric"), "diff": h.get("diff"), "interval": h.get("interval"),
                                  "n": h.get("n"), "n_units": h.get("n_units"), "status": h.get("status")} if h else None,
                     "interaction": (((state.get("recheck") or {}).get("sweeps") or {}).get(s["id"]) or {}).get(
                         "interaction")})
    decided = sum(counts[k] for k in ("adopted", "not confirmed", "default kept"))
    marks = state.get("unsupported_profiles") or {}
    dropped = dropped_arms(state)
    unsupported = {p: {"reason": m.get("reason"), "source": m.get("source"),
                       "dropped": {sid: sorted(a for a, d in arms.items() if d.get("profile") == p)
                                   for sid, arms in dropped.items() if any(d.get("profile") == p for d in arms.values())}}
                   for p, m in sorted(marks.items())}
    return {"schema": "paperparse-sweeps-report/1", "sweeps_sha256": cfg.get("sha256"),
            **({"unsupported_profiles": unsupported} if unsupported else {}),
            "split_sha256": state.get("split_sha256"), "counts": counts, "decided": decided,
            "expected_false_adoptions": round(decided * 0.05, 2), "summary": rows, "sweeps": {
                s["id"]: {"definition": s, **(sweeps.get(s["id"]) or {})} for s in cfg["sweeps"]},
            "recheck": state.get("recheck"), "adopted": state.get("adopted")}


def dropped_arms(state: dict) -> dict:
    """``{sweep: {arm: {profile, reason}}}`` of the arms dropped for an unsupported profile (PKG-188)."""
    return {sid: dict(r["dropped"]) for sid, r in sorted((state.get("sweeps") or {}).items()) if (r or {}).get("dropped")}


def render_md(rep: dict, split: dict | None = None) -> str:
    c = rep["counts"]
    sp = ""
    if split:
        tot = {"tuning": 0, "held_out": 0, "excluded": 0}
        for v in (split.get("counts") or {}).values():
            for k in tot:
                tot[k] += int(v.get(k) or 0)
        sp = (f"split {str(split.get('sha256'))[:12]}: {tot['held_out']} held-out / {tot['tuning']} selection / "
              f"{tot['excluded']} excluded queries, {split.get('components')} units; ")
    L = [f"sweep file sha256: {rep['sweeps_sha256']}", "",
         sp + f"adopted {c['adopted']} (confirmed {c['confirmed']}) · not confirmed {c['not confirmed']} · default "
              f"kept {c['default kept']} · blocked {c['blocked']} · pending {c['pending']} · failed {c['failed']}"
         + (f" · checked {c['checked']}" if c.get("checked") else ""), "",
         f"With {rep['decided']} decided sweeps at 95 %, about {rep['expected_false_adoptions']:g} false adoption(s) "
         f"are expected if every default were truly best; the held-out confirmation is the guard.", "",
         "## Summary (held-out numbers only)", "",
         "| sweep | outcome | adopted | held-out metric | held-out gain | interval | units | confirmation | judged |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rep["summary"]:
        h = r.get("held_out") or {}
        L.append(f"| {r['id']} {r['title']} | {r['status']} | {json.dumps(r['adopted']) if r['adopted'] else '–'} | "
                 f"{h.get('metric') or '–'} | {_n(h.get('diff'))} | {_iv(h.get('interval'))} | {_n(h.get('n_units'))} | "
                 f"{r.get('confirmation') or '–'} | {'yes' if r.get('judged') else 'no'} |")
    up = rep.get("unsupported_profiles") or {}
    if up:
        L += ["", "## Unsupported profiles", "",
              "| profile | reason | source | sweeps and arms dropped |", "|---|---|---|---|"]
        for p, m in up.items():
            dr = "; ".join(f"{sid}: {', '.join(arms)}" for sid, arms in (m.get("dropped") or {}).items()) or "none"
            L.append(f"| {p} | {str(m.get('reason') or '').replace('|', '/')} | {m.get('source')} | {dr} |")
    rc = (rep.get("recheck") or {}).get("sweeps") or {}
    if rc:
        L += ["", "Re-check under the final state" + ("" if (rep.get("recheck") or {}).get("done") else
                                                       " (not complete)") + ": " + "; ".join(
            f"{k}: {v.get('interaction') or v.get('status')}" for k, v in rc.items())]
    for sid, s in rep["sweeps"].items():
        d = s["definition"]
        L += ["", f"## {sid} — {d['title']}", "",
              f"- grid ({'joint' if d.get('joint') else 'coordinate-wise'}): "
              + "; ".join(f"{p} ∈ {json.dumps(v)}" for p, v in d["params"].items()),
              f"- default: {json.dumps(d['default'])}; primary {d['primary_metric']} on {', '.join(d['sets']['primary'])};"
              f" min gain {json.dumps(d['min_gain'])} points; rule {d.get('rule', 'gain')}",
              f"- outcome: **{s.get('status', 'pending')}** — {s.get('why') or ''}"]
        if d.get("not_swept"):
            L.append("- not swept: " + "; ".join(f"{p} = {json.dumps(v)}" for p, v in d["not_swept"].items())
                     + (f" ({d['not_swept_why']})" if d.get("not_swept_why") else ""))
        if d.get("resweep"):
            L.append("- reduced full-build grid (index.json resweep; visit 2)")
        if s.get("clamped"):
            L.append(f"- clamped to the index size: {json.dumps(s['clamped'])}")
        if s.get("not_applicable"):
            L.append(f"- not applicable: {len(s['not_applicable'])} arm(s) (e.g. "
                     f"{next(iter(s['not_applicable'].items()))[1]})")
        for arm in sorted(s.get("dropped") or {}):
            L.append(f"- {arm}: {(s.get('not_applicable') or {}).get(arm) or 'not applicable'}")
        bad = {k: v for k, v in (s.get("arm_status") or {}).items() if (v or {}).get("status") != "ok"}
        if bad:
            L.append("- arms not scored (failed / partial, never selected): " + "; ".join(
                f"{k} ({v.get('status')}: {v.get('reason')})" for k, v in bad.items()))
        if s.get("not_run"):
            L.append("- not run: " + "; ".join(f"{k} ({v})" for k, v in s["not_run"].items()))
        if s.get("commands"):
            L.append("- next: " + " ; ".join(s["commands"]))
        sel = s.get("selection") or {}
        table = sel.get("table") or s.get("table")
        if table:
            L += ["", f"### Selection table {TUNING_LABEL}", ""]
            if "arm" in table[0]:
                L += [f"| arm {TUNING_LABEL} | {sel.get('metric')} | 95 % CI | vs default | interval | units | "
                      f"status | secondary |", "|---|---|---|---|---|---|---|---|"]
                for r in table:
                    vd = r.get("vs_default") or {}
                    tag = " (default)" if r.get("default") else (" (comparison, never selected)"
                                                                 if r.get("comparison") else "")
                    if r.get("on_subset"):
                        tag += " (on H)"
                    L.append(f"| {r['arm']}{tag} {TUNING_LABEL} | {_n(r.get('mean'))} | {_iv(r.get('ci'))} | "
                             f"{_n(vd.get('diff'))} | {_iv(vd.get('interval'))} | {_n(r.get('n_units'))} | "
                             f"{r.get('status')} | {json.dumps(r.get('secondary') or {})} |")
            else:
                cols = [k for k in table[0] if not k.startswith("_")]
                L += ["| " + " | ".join(cols) + f" | {TUNING_LABEL} |", "|" + "---|" * (len(cols) + 1)]
                L += ["| " + " | ".join(_n(r.get(k)) for k in cols) + f" | {TUNING_LABEL} |" for r in table]
            L += ["", f"- selected {TUNING_LABEL}: {sel.get('winner')} ({sel.get('status')}; gain "
                      f"{_n(sel.get('gain'))} {_iv(sel.get('interval'))}; tie-break step {sel.get('tiebreak_step')}; "
                      f"{sel.get('why')})"]
            if sel.get("branch") == "alt" and sel.get("alt"):
                al = sel["alt"]
                L.append(f"- branch {TUNING_LABEL}: second pre-registered branch, {al['metric']} cut by "
                         f"{al['cut']:.0%} {_iv(al.get('interval'))}")
            if sel.get("removal"):
                L.append(f"- keep rule {TUNING_LABEL}: removed (the default does not beat it by the keep rule's gain)")
            if sel.get("must_not_lose_empty"):
                L.append(f"- must-not-lose sets without a counting query {TUNING_LABEL}: "
                         + ", ".join(sel["must_not_lose_empty"]))
            if sel.get("skipped"):
                L.append(f"- skipped candidates {TUNING_LABEL}: " + "; ".join(f"{x['arm']} ({x['why']})"
                                                                              for x in sel["skipped"]))
        hs = s.get("hosted_subset")
        if hs:  # PKG-191: the hosted comparison arms against the default re-scored on the same subset
            L += ["", f"### Hosted comparison on the subset H ({hs.get('n')} papers, sha256 "
                      f"{str(hs.get('sha256'))[:12]}; {hs.get('metric')})", ""]
            if hs.get("stale"):
                L.append(f"**not comparable: subset stale** — {'; '.join(hs['stale'])}")
                L.append("")
            ref = hs.get("default_on_subset")
            L += [f"| arm (on H) | {hs.get('metric')} | n | units | vs {ref or 'default on H'} | interval |",
                  "|---|---|---|---|---|---|"]
            for a, r in (hs.get("rows") or {}).items():
                vd = r.get("vs_default_on_subset") or {}
                L.append(f"| {a} | {_n(r.get('mean'))} | {_n(r.get('n'))} | {_n(r.get('n_units'))} | "
                         f"{_n(vd.get('diff')) if a != ref else '(reference)'} | {_iv(vd.get('interval'))} |"
                         if r.get("status") != "absent" else f"| {a} | – | – | – | absent | – |")
            L.append("")
        h = _held(s)
        if h:
            L.append(f"- held-out: {h.get('metric')} {_n(h.get('diff'))} {_iv(h.get('interval'))}, "
                     f"{_n(h.get('n_units'))} units — {h.get('status') or (s.get('adoption') or {}).get('confirmation')}")
        elif s.get("adoption"):
            L.append(f"- held-out: {(s.get('adoption') or {}).get('confirmation') or 'none'}")
        if s.get("interaction"):
            L.append(f"- interaction: {s['interaction']}")
    return "\n".join(L) + "\n"


def tunables_md(cfg: dict, state: dict) -> str:
    """The first table of ``reports/bench.md``: every tunable with its default, adopted value, held-out gain and
    outcome."""
    sweeps = state.get("sweeps") or {}
    L = [TUNABLES_MARK[0], "## Tunables (sweeps; held-out numbers)", "",
         "| sweep | tunable | default | adopted | held-out gain | interval | outcome |", "|---|---|---|---|---|---|---|"]
    for s in cfg["sweeps"]:
        r = sweeps.get(s["id"]) or {}
        h = _held(r) or {}
        st = r.get("status", "pending")
        conf = (r.get("adoption") or {}).get("confirmation")
        label = {"adopted": "confirmed" if conf == "confirmed" else f"adopted ({conf or 'unconfirmed'})"}.get(st, st)
        for p in s["params"]:
            adopted = (r.get("adopted_values") or {}).get(p) if st == "adopted" else None
            L.append(f"| {s['id']} | {p} | {json.dumps(s['default'].get(p))} | "
                     f"{json.dumps(adopted) if adopted is not None else '–'} | {_n(h.get('diff'))} | "
                     f"{_iv(h.get('interval'))} | {label} |")
    L.append(TUNABLES_MARK[1])
    return "\n".join(L)


def put_tunables(md: str, table: str) -> str:
    """``md`` with the tunables table as its first table (after the title line), replacing an older one."""
    a, b = TUNABLES_MARK
    if a in md and b in md:
        head, rest = md.split(a, 1)
        _, tail = rest.split(b, 1)
        return head + table + tail
    lines = md.split("\n")
    if lines and lines[0].startswith("#"):
        return "\n".join([lines[0], "", table, ""] + lines[1:])
    return table + "\n\n" + md


def write(root: Path, cfg: dict, state: dict, split: dict | None = None) -> tuple[Path, Path]:
    """``reports/sweeps-detail.json`` and ``reports/sweeps.md``; the tunables table into ``reports/bench.md``
    when it exists. (The ``sweeps`` stage's own ``reports/sweeps.{json,md}`` carry the same summary.)"""
    from paperparse_ext.index.layout import write_json_atomic, write_text_atomic
    root = Path(root)
    rep = build(cfg, state)
    out = root / "reports"
    out.mkdir(parents=True, exist_ok=True)
    jp, mp = out / "sweeps-detail.json", out / "sweeps.md"
    write_json_atomic(jp, rep)
    write_text_atomic(mp, render_md(rep, split))
    bp = out / "bench.md"
    if bp.is_file():
        write_text_atomic(bp, put_tunables(bp.read_text(encoding="utf-8"), tunables_md(cfg, state)))
    return jp, mp


# --- emit-config ----------------------------------------------------------------------------------

def _neighbours(grid: list, value) -> list:
    keys = [S._canon(x) for x in grid]
    try:
        i = keys.index(S._canon(value))
    except ValueError:
        return [value]
    return [grid[j] for j in range(max(0, i - 1), min(len(grid), i + 2))]


SN_RESCORE = [200, 500, 1000]  # the exact-rescore depths of [D85] S-N, crossed on the full build (visit 2)


def _resweep_first_stage(s: dict, cur: dict) -> dict:
    """S-N's reduced full-build grid: the adopted type only; its first build parameter and its search parameter
    at the neighbours of the adopted value, the other build parameter fixed, crossed with the rescore depth
    (≤ 27 combinations, within the ann stage's 64)."""
    t = cur.get("ann.type") or s["default"].get("ann.type")
    p = s["params"]
    out = {"ann.type": [t]}
    if t == "hnsw":
        out["ann.hnsw.M"] = _neighbours(p["ann.hnsw.M"], cur["ann.hnsw.M"])
        out["ann.hnsw.efConstruction"] = [cur["ann.hnsw.efConstruction"]]
        out["ann.hnsw.efSearch"] = _neighbours(p["ann.hnsw.efSearch"], cur["ann.hnsw.efSearch"])
    elif t == "ivfpq":
        out["ann.ivfpq.nlist"] = _neighbours(p["ann.ivfpq.nlist"], cur["ann.ivfpq.nlist"])
        out["ann.ivfpq.m"] = [cur["ann.ivfpq.m"]]
        out["ann.ivfpq.nprobe"] = _neighbours(p["ann.ivfpq.nprobe"], cur["ann.ivfpq.nprobe"])
    else:
        out["ann.binary.rescore"] = _neighbours(p["ann.binary.rescore"], cur["ann.binary.rescore"])
    if t != "binary":
        depth = cur.get("ann.rescore") if cur.get("ann.rescore") in SN_RESCORE else 500
        out["ann.rescore"] = _neighbours(SN_RESCORE, depth)
    return out


def emit_config(cfg: dict, state: dict, template: dict, *, base: dict | None = None,
                allow_incomplete: bool = False) -> dict:
    """The template with every ``"{{sweep:<knob>}}"`` replaced by the adopted value (else the sweep's default;
    an ``@base`` default resolved on ``base``, the configuration the sweeps started from), ``"{{sweeps:params}}"``
    by the adopted ``search()`` params, plus ``sweeps_sha256``, ``sweeps_adopted`` (the starting state of the
    full build's sweeps) and ``resweep`` (for the sweeps flagged ``resweep_on_full``: the neighbours of the
    adopted value in the original grid; S-N: ``_resweep_first_stage``). Raises ValueError while a sweep is not
    final (unless ``allow_incomplete``), for a placeholder of an unknown knob, or an ``@base`` without ``base``."""
    sw = state.get("sweeps") or {}
    open_ = [s["id"] for s in cfg["sweeps"] if (sw.get(s["id"]) or {}).get("status") not in S.FINAL]
    if open_ and not allow_incomplete:
        raise ValueError(f"sweeps not final: {open_} (finish them, or --allow-incomplete)")
    adopted = (state.get("adopted") or {}).get("values") or {}
    defaults, grids = {}, {}
    for s in cfg["sweeps"]:
        for p, v in s["default"].items():
            defaults[p], grids[p] = v, s["params"][p]

    def value(name):
        if name in adopted:
            return copy.deepcopy(adopted[name])
        if name not in defaults:
            raise ValueError(f"placeholder {{{{sweep:{name}}}}}: no sweep has the knob {name!r}")
        if defaults[name] == S.BASE_DEFAULT:
            if base is None:
                raise ValueError(f"{name} defaults to @base: give the base configuration to resolve it")
            return S.base_value(name, base, grids[name])
        return copy.deepcopy(defaults[name])

    def fill(x):
        if isinstance(x, dict):
            return {k: fill(v) for k, v in x.items()}
        if isinstance(x, list):
            return [fill(v) for v in x]
        if isinstance(x, str):
            m = _PH.match(x)
            if m:
                kind, name = m.groups()
                if kind == "sweeps":
                    if name == "params":
                        return copy.deepcopy((state.get("adopted") or {}).get("params") or {})
                    raise ValueError(f"unknown placeholder {x!r}")
                return value(name)
        return x
    out = fill(copy.deepcopy(template))
    out["sweeps_sha256"] = cfg.get("sha256")
    # build-specific first-stage tuning (ann_key, ef_search, nprobe) belongs to the pilot's builds: only the
    # first-stage type travels; the full index's default build applies until its own S-N decides
    out["sweeps_adopted"] = {"values": copy.deepcopy(adopted),
                             "params": {k: copy.deepcopy(v) for k, v in
                                        ((state.get("adopted") or {}).get("params") or {}).items()
                                        if k not in S.ANN_TUNED}}
    dropped = dropped_arms(state)
    if dropped:  # R15: the release of the full build (and its --sample-of) lists them
        out["sweeps_adopted"]["dropped_arms"] = dropped
    marks = {p: {"reason": m.get("reason")} for p, m in sorted((state.get("unsupported_profiles") or {}).items())
             if m.get("source") == "index.json"}  # the repository's marks travel with the checkout
    if marks:
        out["unsupported_profiles"] = marks
    res = {}
    for s in cfg["sweeps"]:
        if not s.get("resweep_on_full"):
            continue
        cur = S.reference_values(s, state, base)
        if s.get("rule") == "first_stage":
            res[s["id"]] = _resweep_first_stage(s, {**cur, **{k: v for k, v in adopted.items() if k.startswith("ann.")}})
        else:
            res[s["id"]] = {p: _neighbours(vals, cur[p]) for p, vals in s["params"].items()}
    out["resweep"] = res
    left = [m for m in re.findall(r"\{\{sweeps?:[^{}]+\}\}", json.dumps(out))]
    if left:
        raise ValueError(f"unfilled placeholders {left}")
    return out
